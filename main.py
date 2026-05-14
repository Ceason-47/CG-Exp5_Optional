import taichi as ti

ti.init(arch=ti.gpu)

res_x, res_y = 800, 600
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(res_x, res_y))

light_pos_x = ti.field(ti.f32, shape=())
light_pos_y = ti.field(ti.f32, shape=())
light_pos_z = ti.field(ti.f32, shape=())
max_bounces = ti.field(ti.i32, shape=())

MAT_DIFFUSE = 0
MAT_MIRROR = 1
MAT_GLASS = 2  # 新增玻璃材质

@ti.func
def normalize(v):
    return v / v.norm(1e-5)

@ti.func
def reflect(I, N):
    return I - 2.0 * I.dot(N) * N

@ti.func
def refract(I, N, ior):
    """根据斯涅尔定律计算折射向量，并判断是否发生全反射 (TIR)"""
    cosi = ti.math.clamp(I.dot(N), -1.0, 1.0)
    eta_i = 1.0
    eta_t = ior
    n = N
    
    # 判断光线是从外部进入还是从内部射出
    if cosi < 0:
        cosi = -cosi
    else:
        # 从内部射出，法线反向，折射率倒置
        eta_i, eta_t = eta_t, eta_i
        n = -N
        
    eta = eta_i / eta_t
    k = 1.0 - eta * eta * (1.0 - cosi * cosi)
    
    is_tir = k < 0.0 # 全反射判定
    out_dir = ti.Vector([0.0, 0.0, 0.0])
    if not is_tir:
        out_dir = eta * I + (eta * cosi - ti.sqrt(k)) * n
        
    return out_dir, is_tir

@ti.func
def schlick_fresnel(cosi, ior):
    """计算菲涅尔反射率，决定反射与折射的能量占比"""
    r0 = (1.0 - ior) / (1.0 + ior)
    r0 = r0 * r0
    return r0 + (1.0 - r0) * ((1.0 - cosi) ** 5)

@ti.func
def intersect_sphere(ro, rd, center, radius):
    t = -1.0
    normal = ti.Vector([0.0, 0.0, 0.0])
    oc = ro - center
    b = 2.0 * oc.dot(rd)
    c = oc.dot(oc) - radius * radius
    delta = b * b - 4.0 * c
    if delta > 0:
        t1 = (-b - ti.sqrt(delta)) / 2.0
        if t1 > 0:
            t = t1
            p = ro + rd * t
            normal = normalize(p - center)
    return t, normal

@ti.func
def intersect_plane(ro, rd, plane_y):
    t = -1.0
    normal = ti.Vector([0.0, 1.0, 0.0])
    if ti.abs(rd.y) > 1e-5:
        t1 = (plane_y - ro.y) / rd.y
        if t1 > 0:
            t = t1
    return t, normal

@ti.func
def scene_intersect(ro, rd):
    min_t = 1e10
    hit_n = ti.Vector([0.0, 0.0, 0.0])
    hit_c = ti.Vector([0.0, 0.0, 0.0])
    hit_mat = MAT_DIFFUSE

    # 左侧：原红球改为玻璃材质
    t, n = intersect_sphere(ro, rd, ti.Vector([-1.2, 0.0, 0.0]), 1.0)
    if 0 < t < min_t:
        min_t = t
        hit_n = n
        hit_c = ti.Vector([0.95, 0.95, 1.0]) # 玻璃自带极微弱的偏蓝色调
        hit_mat = MAT_GLASS

    # 右侧：银色镜面球
    t, n = intersect_sphere(ro, rd, ti.Vector([1.2, 0.0, 0.0]), 1.0)
    if 0 < t < min_t:
        min_t = t
        hit_n = n
        hit_c = ti.Vector([0.9, 0.9, 0.9])
        hit_mat = MAT_MIRROR

    # 地板
    t, n = intersect_plane(ro, rd, -1.0)
    if 0 < t < min_t:
        min_t = t
        hit_n = n
        hit_mat = MAT_DIFFUSE
        p = ro + rd * t
        grid_scale = 2.0
        ix = ti.floor(p.x * grid_scale)
        iz = ti.floor(p.z * grid_scale)
        if (ix + iz) % 2 == 0:
            hit_c = ti.Vector([0.3, 0.3, 0.3])
        else:
            hit_c = ti.Vector([0.8, 0.8, 0.8])

    return min_t, hit_n, hit_c, hit_mat

@ti.kernel
def render():
    light_pos = ti.Vector([light_pos_x[None], light_pos_y[None], light_pos_z[None]])
    bg_color = ti.Vector([0.05, 0.15, 0.2])
    
    samples_per_pixel = 4 # 抗锯齿采样次数

    for i, j in pixels:
        pixel_color_sum = ti.Vector([0.0, 0.0, 0.0])
        
        # 抗锯齿：在当前像素内进行多次随机采样
        for sample in range(samples_per_pixel):
            # 引入随机抖动 (Jitter)
            jitter_x = ti.random() - 0.5
            jitter_y = ti.random() - 0.5
            
            u = (i + jitter_x - res_x / 2.0) / res_y * 2.0
            v = (j + jitter_y - res_y / 2.0) / res_y * 2.0
            
            ro = ti.Vector([0.0, 1.0, 5.0])
            rd = normalize(ti.Vector([u, v - 0.2, -1.0]))

            final_color = ti.Vector([0.0, 0.0, 0.0])
            throughput = ti.Vector([1.0, 1.0, 1.0])
            
            for bounce in range(max_bounces[None]):
                t, N, obj_color, mat_id = scene_intersect(ro, rd)
                
                if t > 1e9:
                    final_color += throughput * bg_color
                    break
                    
                p = ro + rd * t
                
                if mat_id == MAT_MIRROR:
                    ro = p + N * 1e-4
                    rd = normalize(reflect(rd, N))
                    throughput *= 0.8 * obj_color 
                    
                elif mat_id == MAT_GLASS:
                    ior = 1.5 # 玻璃的折射率
                    cosi = ti.math.clamp(rd.dot(N), -1.0, 1.0)
                    
                    refract_dir, is_tir = refract(rd, N, ior)
                    
                    # 使用菲涅尔方程计算反射的概率
                    refl_prob = 1.0
                    if not is_tir:
                        c = cosi if cosi > 0 else -cosi
                        refl_prob = schlick_fresnel(c, ior)
                    
                    # 随机轮盘赌：根据概率决定光线是反射还是折射
                    if ti.random() < refl_prob:
                        # 反射 (包含全反射的情况)
                        ro = p + N * 1e-4 if cosi < 0 else p - N * 1e-4
                        rd = normalize(reflect(rd, N))
                    else:
                        # 折射透射
                        ro = p - N * 1e-4 if cosi < 0 else p + N * 1e-4
                        rd = normalize(refract_dir)
                    
                    throughput *= obj_color # 玻璃透光时的颜色损耗
                    
                elif mat_id == MAT_DIFFUSE:
                    L = normalize(light_pos - p)
                    
                    shadow_ray_orig = p + N * 1e-4
                    shadow_t, _, _, shadow_mat = scene_intersect(shadow_ray_orig, L)
                    
                    dist_to_light = (light_pos - p).norm()
                    in_shadow = 0.0
                    
                    # 细节：如果阴影射线的遮挡物是玻璃，我们让光线穿透，这样阴影更真实
                    if shadow_t < dist_to_light and shadow_mat != MAT_GLASS:
                        in_shadow = 1.0
                        
                    ambient = 0.2 * obj_color
                    direct_light = ambient 
                    
                    if in_shadow == 0.0:
                        diff = ti.max(0.0, N.dot(L))
                        diffuse = 0.8 * diff * obj_color
                        direct_light += diffuse
                    
                    final_color += throughput * direct_light
                    break

            pixel_color_sum += final_color

        # 将多次采样的颜色平均
        avg_color = pixel_color_sum / samples_per_pixel
        pixels[i, j] = ti.math.clamp(avg_color, 0.0, 1.0)

def main():
    window = ti.ui.Window("Advanced Ray Tracing (Glass + MSAA)", (res_x, res_y))
    canvas = window.get_canvas()
    gui = window.get_gui()
    
    light_pos_x[None] = 2.0
    light_pos_y[None] = 4.0
    light_pos_z[None] = 3.0
    max_bounces[None] = 4 # 提升默认弹射次数以更好地观察玻璃内的多次折射

    while window.running:
        render()
        canvas.set_image(pixels)
        
        with gui.sub_window("Controls", 0.75, 0.05, 0.23, 0.22):
            light_pos_x[None] = gui.slider_float('Light X', light_pos_x[None], -5.0, 5.0)
            light_pos_y[None] = gui.slider_float('Light Y', light_pos_y[None], 1.0, 8.0)
            light_pos_z[None] = gui.slider_float('Light Z', light_pos_z[None], -5.0, 5.0)
            max_bounces[None] = gui.slider_int('Max Bounces', max_bounces[None], 1, 6)

        window.show()

if __name__ == '__main__':
    main()