"""
Reimplementation of MPM for Snow Simulation with Taichi
"""


### NOTES ON TAICHI LANG ###
# All outermost for loops in taichi.kernels are parallelized
# For atomic operations on global variables (https://docs.taichi-lang.org/docs/operator):
# @ti.kernel
# def sum():
#    for i in x:
#        # Approach 1: OK
#        total[None] += x[i]
#
#        # Approach 2: OK
#        ti.atomic_add(total[None], x[i])
#
#        # Approach 3: Wrong result since the operation is not atomic.
#        total[None] = total[None] + x[i]


import math
import taichi as ti
import taichi.math as tm

from wall import Wall


# Initialize Taichi environment
ti.init(arch=ti.cpu, default_fp=ti.f64, random_seed=0)

dt = 2e-4

# Define a Taichi field
n = 480
WINDOW_WIDTH = n*2
WINDOW_HEIGHT = n

# Grid parameters
GRID_COL = 80
GRID_ROW = 80
GRID_KERNEL_LENGTH = 5  # particles only affect GRID_KERNEL_LENGTH^2 cells around it
h = WINDOW_WIDTH / GRID_COL  # grid spacing; max grid cell index i * h = max x distance

nu = 0.2  # Poisson's Ratio
young_modu = 1e4  # Young's Modulus
xi = 5  # ξ
mu_0 = young_modu/2/(1 + nu)
lambda_0 = young_modu * nu / (1 + nu) / (1 - 2*nu)
THETA_C = 1.4e-2
THETA_S = 5e-3

# Obstacles
N_OBSTACLES = 1
obstacle_field = Wall.field(shape=(N_OBSTACLES,))
wall_center = tm.vec2(WINDOW_WIDTH//2, WINDOW_HEIGHT//4)
obstacle_field[0] = Wall(center=wall_center, center_grid=wall_center//h, normal=tm.vec2(0, 1), vel=tm.vec2(0, 0), mu=1.)
obstacles_begin_field = ti.field(dtype=tm.vec2, shape=(N_OBSTACLES,))
obstacles_begin_field[0] = tm.vec2(0, WINDOW_HEIGHT//4 - 4, 0)
obstacles_end_field = ti.field(dtype=tm.vec2, shape=(N_OBSTACLES,))
obstacles_end_field[0] = tm.vec2(WINDOW_WIDTH, WINDOW_HEIGHT//4 - 4, 0)


# Define particles
@ti.dataclass
class Particle:
    mass: float
    volume: float
    position: tm.vec2
    velocity: tm.vec2
    F_p: tm.mat2  # plastic deformation gradient
    F_e: tm.mat2  # elastic deformation gradient
    grad_velocity: tm.mat2


# Squares
square_width_1 = 0.15 * WINDOW_WIDTH
square_width_2 = 0.1 * WINDOW_WIDTH
num_particles_1 = 1024
num_particles_2 = 512
N_PARTICLES = num_particles_1 + num_particles_2

particle_field = Particle.field(shape=(N_PARTICLES,))
PARTICLE_INIT_MASS = 6.25e-3
ALPHA = 0.95  # blending coefficient for PIC and FLIP updates to particle velocity


# Define grid
@ti.dataclass
class Cell:
    mass: float
    velocity: tm.vec2
    prev_velocity: tm.vec2
    force: tm.vec2


grid_field = Cell.field(shape=(GRID_COL, GRID_ROW, 1))


# Kernels and functions
@ti.kernel
def init_particles():
    for n in range(N_PARTICLES):  # Parallelized over all particles
        particle_field[n].mass = PARTICLE_INIT_MASS
        particle_field[n].F_p = tm.eye(2)
        particle_field[n].F_e = tm.eye(2)
        particle_field[n].volume = 0.
        particle_field[n].grad_velocity = ti.zero(2)
    for n in range(num_particles_1):
        x_pos = square_width_1 * ti.random()
        y_pos = square_width_1 * ti.random()
        particle_field[n].position = [WINDOW_WIDTH/2 + tm.cos(math.pi/4)*x_pos - tm.sin(math.pi/4)*y_pos,
                                      0.6 * WINDOW_HEIGHT + tm.sin(math.pi/4)*x_pos + tm.sin(math.pi/4)*y_pos]
        particle_field[n].velocity = [0, -10 * WINDOW_HEIGHT]
    for n in range(num_particles_2):
        x_pos = square_width_2 * ti.random()
        y_pos = square_width_2 * ti.random()
        particle_field[n+num_particles_1].position = [WINDOW_WIDTH*3/5 + x_pos,
                                      0.9 * WINDOW_HEIGHT + y_pos]
        particle_field[n+num_particles_1].velocity = [-4.5*WINDOW_WIDTH, -10 * WINDOW_HEIGHT]


@ti.func
def b_spline(x):
    """
    1D cubic B-spline.

    N(x) = { 1/2|x|^3 - x^2 + 2/3, 0 <= |x| < 1
             -1/6|x|^3 + x^2 -2|x| + 4/3, 1 <= |x| < 2
             0, otherwise
           }
    """
    n_x = 0.
    abs_x = abs(x)
    if abs_x < 1:
        n_x = 0.5*abs_x**3 - x**2 + 2/3
    elif abs_x < 2:
        n_x = -1/6*abs_x**3 + x**2 - 2*abs_x + 4/3
    return n_x


@ti.func
def db_spline_dx(x):
    """
    Derivative of 1D cubic B-spline.

    N(x) = { 1/2|x|^3 - x^2 + 2/3, 0 <= |x| < 1
             -1/6|x|^3 + x^2 -2|x| + 4/3, 1 <= |x| < 2
             0, otherwise
           }
    
    Args:
        x: float
    
    Returns:
        grad_x: float
    """
    grad_x = 0.
    if x >= 0 and x < 1:
        grad_x = 1.5*x**2 - 2*x
    elif x > -1 and x < 0:
        grad_x = -1.5*x**2 - 2*x
    elif x >= 1 and x < 2:
        grad_x = -0.5*x**2 + 2*x - 2
    elif x > -2 and x <= -1:
        grad_x = 0.5*x**2 + 2*x + 2
    else:
        grad_x = 0.
    return grad_x


@ti.func
def compute_weight(x, i, j):
    """
    Given a 2D coordinate, computes the dyadic products of two 1D cubic B-splines to generate interpolation weights to transfer quantities from particles to grids and back

    Args:
        x: tm.vec3
        i: grid index
        j: grid index

    Returns:
        w (float)
    """
    w = b_spline(1/h*x[0] - i) * b_spline(1/h*x[1] - j)
    return w


@ti.func
def compute_grad_weight(x, i, j):
    """
    Given a 2D coordinate, computes the gradient of the dyadic products of two 1D cubic B-splines used to generate interpolation weights to transfer quantities from particles to grids and back

    Args:
        x: tm.vec3
        i: grid index
        j: grid index

    Returns:
        grad_w: tm.vec2
    """
    a = 1/h*(x[0] - i*h)
    b = 1/h*(x[1] - j*h)
    x_spline = b_spline(a)
    y_spline = b_spline(b)
    grad_x = db_spline_dx(a) * y_spline / h
    grad_y = x_spline * db_spline_dx(b) / h
    grad_w = tm.vec2(grad_x, grad_y)
    return grad_w


@ti.kernel
def particle_to_grid():
    """
    Transfer mass and velocity from particles to grid.
    """
    for i in range(GRID_COL*GRID_ROW):  # Parallellize over grid cells
        col = i % GRID_COL
        row = i // GRID_COL
        grid_field[col, row, 0].mass = 0.
        grid_field[col, row, 0].velocity = [0, 0]
        grid_field[col, row, 0].prev_velocity = [0, 0]
    for j in range(N_PARTICLES*GRID_KERNEL_LENGTH**2):
        p = j % N_PARTICLES
        k = j // N_PARTICLES
        col_offset = k % GRID_KERNEL_LENGTH
        row_offset = k // GRID_KERNEL_LENGTH
        particle_pos = particle_field[p].position
        particle_grid_idx = (particle_pos / h).cast(int)
        weight = compute_weight(particle_pos,
                                particle_grid_idx[0] + col_offset - 1,
                                particle_grid_idx[1] + row_offset - 1)
        grid_field[particle_grid_idx[0] + col_offset, particle_grid_idx[1] + row_offset, 0].mass += particle_field[p].mass * weight
    for j in range(N_PARTICLES*GRID_KERNEL_LENGTH**2):
        p = j % N_PARTICLES
        k = j // N_PARTICLES
        col_offset = k % GRID_KERNEL_LENGTH
        row_offset = k // GRID_KERNEL_LENGTH
        particle_pos = particle_field[p].position
        particle_grid_idx = (particle_pos / h).cast(int)
        weight = compute_weight(particle_pos,
                                particle_grid_idx[0] + col_offset - 1,
                                particle_grid_idx[1] + row_offset - 1)
        if weight > 0:
            grid_col = particle_grid_idx[0] + col_offset
            grid_row = particle_grid_idx[1] + row_offset
            grid_field[grid_col, grid_row, 0].prev_velocity += particle_field[p].velocity * particle_field[p].mass * weight / grid_field[grid_col, grid_row, 0].mass


@ti.kernel
def compute_particle_volumes():
    """
    Estimates each particle's volume.
    """
    for n in range(N_PARTICLES):  # Parallelized over all particles
        density = 0.
        particle_grid_idx = (particle_field[n].position / h).cast(int)
        for col in range(GRID_KERNEL_LENGTH):
            for row in range(GRID_KERNEL_LENGTH):
                weight = compute_weight(particle_field[n].position, particle_grid_idx[0] + col - 1, particle_grid_idx[1] + row - 1)
                density += grid_field[particle_grid_idx[0] + col, particle_grid_idx[1] + row, 0].mass * weight / h**2
        particle_field[n].volume = particle_field[n].mass / density


@ti.func
def cauchy_stress(particle):
    """
    Returns the Cauchy stress tensor for a particle

    Args:
        particle: Particle
    
    Returns:
        Sigma: tm.mat2
    """
    J_p = particle.F_p.determinant()
    J_e = particle.F_e.determinant()
    mu = mu_0 * ti.exp(xi*(1-J_p))
    lambda_ = lambda_0 * ti.exp(xi*(1-J_p))
    R_e, S_e = ti.polar_decompose(particle.F_e)
    dpsi_dFe = 2*mu*(particle.F_e - R_e) + lambda_*(J_e - 1)*J_e*tm.inverse(particle.F_e).transpose()  # derivative of elasto-plastic energy density function psi with respect to the elastic deformation matrix F_e
    J = (particle.F_e @ particle.F_p).determinant()
    Sigma = 1/J * dpsi_dFe @ particle.F_e.transpose()
    return Sigma


@ti.kernel
def compute_grid_forces():
    """
    Computes grid forces
    """
    for i in range(GRID_COL*GRID_ROW):  # Parallellize over grid cells
        col = i % GRID_COL
        row = i // GRID_COL
        depth = 0
        grid_field[col, row, depth].force = [0, 0]
    for j in range(N_PARTICLES*GRID_KERNEL_LENGTH**2):
        p = j % N_PARTICLES
        k = j // N_PARTICLES
        col_offset = k % GRID_KERNEL_LENGTH
        row_offset = k // GRID_KERNEL_LENGTH
        particle = particle_field[p]
        J = (particle.F_e @ particle.F_p).determinant()
        p_force = J * particle.volume * cauchy_stress(particle)
        particle_grid_idx = (particle.position / h).cast(int)
        weight = compute_weight(particle.position,
                                particle_grid_idx[0] + col_offset - 1,
                                particle_grid_idx[1] + row_offset - 1)
        if weight > 0:
            grad_weight = compute_grad_weight(particle.position,
                                              particle_grid_idx[0] + col_offset - 1,
                                              particle_grid_idx[1] + row_offset - 1)
            grid_field[particle_grid_idx[0] + col_offset, particle_grid_idx[1] + row_offset, 0].force -= p_force @ grad_weight


@ti.kernel
def update_grid_vel():
    """
    Apply grid forces to update grid velocities. Also applies gravity
    """
    g_accel = tm.vec2(0, -9.81) * WINDOW_WIDTH
    for i in range(GRID_COL*GRID_ROW):  # Parallellize over grid cells
        col = i % GRID_COL
        row = i // GRID_COL
        depth = 0
        if grid_field[col, row, depth].mass > 0:
            grid_field[col, row, depth].velocity = grid_field[col, row, depth].prev_velocity + dt / grid_field[col, row, depth].mass * grid_field[col, row, depth].force + dt * g_accel


@ti.kernel
def grid_collisions():
    """
    Update grid velocities to account for body collisions
    """
    for i in range(GRID_COL*GRID_ROW):  # Parallellize over grid cells
        col = i % GRID_COL
        row = i // GRID_COL
        depth = 0
        for o in range(N_OBSTACLES):
            obj = obstacle_field[o]

            # Check if not in collision
            if obj.get_dist_grid(tm.vec2(col, row)) > 0:
                continue

            vel_rel = grid_field[col, row, depth].velocity - obj.vel
            v_n = tm.dot(vel_rel, obj.normal)

            # Skip below condition so snow on the ground stays there
            # if v_n >= 0:
                # continue

            vel_t = vel_rel - obj.normal*v_n
            mag_vel_t = tm.dot(vel_t, vel_t)**0.5
            if mag_vel_t <= -obj.mu*v_n:
                # Sticking impulse
                vel_rel = [0, 0]
            else:
                # Dynamic friction
                vel_rel = vel_t + obj.mu*v_n*vel_t/mag_vel_t
            grid_field[col, row, depth].velocity = vel_rel + obj.vel


@ti.kernel
def update_grid_vel_integration():
    pass


@ti.func
def compute_grad_v_p():
    """
    Computes the gradient of the velocity of each particle, resulting in a matrix.
    grad_v_p = sum_i v_i @ grad_w_ip.T
    """
    for j in range(N_PARTICLES):
        particle_field[j].grad_velocity = ti.zero(2)
        particle_grid_idx = (particle_field[j].position / h).cast(int)
        for col in range(5):
            for row in range(5):
                grad_weight = compute_grad_weight(particle_field[j].position, particle_grid_idx[0] + col - 1, particle_grid_idx[1] + row - 1)
                particle_field[j].grad_velocity += grid_field[particle_grid_idx[0] + col, particle_grid_idx[1] + row, 0].velocity.outer_product(grad_weight)


@ti.kernel
def update_deformation_gradient():
    """
    Update deformation gradient based on new grid velocities
    """
    compute_grad_v_p()
    for i in range(N_PARTICLES):
        particle_field[i].F_e = (tm.eye(2) + dt*particle_field[i].grad_velocity)@particle_field[i].F_e
        F = particle_field[i].F_e @ particle_field[i].F_p
        U, S, V = ti.svd(particle_field[i].F_e)
        for j in range(2):
            if S[j,j] < 1 - THETA_C:
                S[j,j] = 1 - THETA_C
            elif S[j,j] > 1 + THETA_S:
                S[j,j] = 1 + THETA_S
        particle_field[i].F_e = U@S@V.transpose()
        particle_field[i].F_p = V@tm.inverse(S)@U.transpose()@F


@ti.kernel
def update_particle_vel():
    """
    Updates particle velocities from grid velocities
    """
    for n in range(N_PARTICLES):  # Parallelized over all particles
        vel_pic = tm.vec2(0, 0)
        vel_flip = particle_field[n].velocity
        particle_grid_idx = (particle_field[n].position / h).cast(int)
        for col in range(5):
            for row in range(5):
                weight = compute_weight(particle_field[n].position, particle_grid_idx[0] + col - 1, particle_grid_idx[1] + row - 1)
                vel_pic += weight*grid_field[particle_grid_idx[0] + col, particle_grid_idx[1] + row, 0].velocity
                vel_flip += weight*(grid_field[particle_grid_idx[0] + col, particle_grid_idx[1] + row, 0].velocity - grid_field[particle_grid_idx[0] + col, particle_grid_idx[1] + row, 0].prev_velocity)
        particle_field[n].velocity = (1-ALPHA)*vel_pic + ALPHA*vel_flip


@ti.kernel
def particle_collisions():
    """
    Update grid velocities to account for body collisions
    """
    for i in range(N_PARTICLES):  # Parallellize over grid cells
        for o in range(N_OBSTACLES):
            obj = obstacle_field[o]

            # Check if not in collision
            if obj.get_dist(particle_field[i].position) > 0:
                continue

            vel_rel = particle_field[i].velocity - obj.vel
            v_n = tm.dot(vel_rel, obj.normal)

            # Skip below condition so snow on the ground stays there
            # if v_n >= 0:
                # continue

            vel_t = vel_rel - obj.normal*v_n
            mag_vel_t = tm.dot(vel_t, vel_t)**0.5
            if mag_vel_t <= -obj.mu*v_n:
                # Sticking impulse
                vel_rel = [0, 0]
            else:
                # Dynamic friction
                vel_rel = vel_t + obj.mu*v_n*vel_t/mag_vel_t
            particle_field[i].velocity = vel_rel + obj.vel


@ti.kernel
def update_particle_positions():
    """
    Updates particle positions from particle velocities
    """
    for n in range(N_PARTICLES):  # Parallelized over all particles
        particle_field[n].position += dt*particle_field[n].velocity


def pixel_to_relative(x):
    """
    Takes a numpy array Nx2 and normalizes the pixel coordinates to lie between 0 and 1
    """
    x[:,0] /= WINDOW_WIDTH
    x[:,1] /= WINDOW_HEIGHT
    return x


gui = ti.GUI("MPM Snow Simulation", res=(WINDOW_WIDTH, WINDOW_HEIGHT))  # Sets the window title and the resolution
init_particles()
is_first_timestep = True
while gui.running:
    particle_to_grid()
    if is_first_timestep:
        compute_particle_volumes()
        is_first_timestep = False
    compute_grid_forces()
    update_grid_vel()
    grid_collisions()
    # Explicit Euler so skip the implicit update
    # update_grid_vel_integration()
    update_deformation_gradient()
    update_particle_vel()
    particle_collisions()
    update_particle_positions()
    relative_particle_pos = pixel_to_relative(particle_field.position.to_numpy())
    gui.circles(relative_particle_pos[:num_particles_1], radius=4, color=0xf2f0f5)
    gui.circles(relative_particle_pos[num_particles_1:], radius=4, color=0x30BFD8)
    relative_obstacles_begin = pixel_to_relative(obstacles_begin_field.to_numpy())
    relative_obstacles_end = pixel_to_relative(obstacles_end_field.to_numpy())
    gui.lines(begin=relative_obstacles_begin, end=relative_obstacles_end, radius=2, color=0x068587)
    gui.show()
