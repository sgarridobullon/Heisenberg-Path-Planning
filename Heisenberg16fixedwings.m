% =========================================================================
% QUANTUM-INSPIRED PARALLEL-TEMPERING HEISENBERG MULTI-UAV URBAN PLANNER
% Exact Quintic B-Spline Spin-Chain + Adiabatic Augmented Lagrangian (ALM)
% Strictly Collision-Free Urban Routing + Fixed-Wing Non-Holonomic Envelope
% =========================================================================
clear; clc; close all;

%% 1. Fleet, Fixed-Wing Aerodynamic Envelope & Urban District Setup
num_drones = 3;
num_spins  = 11;   % 3 start + 5 free + 3 end (exact C^2 boundary clamping)
num_eval   = 180;  % Dense collocation points prevents corner clipping
T_total    = 14.2; % 14.2 s horizon centers ~215 m avenue airspeed around 16 m/s
g_acc      = 9.81;

% Tactical Fixed-Wing Non-Holonomic & Aerodynamic Envelope
V_min       = 12.0;                  % Aerodynamic stall speed floor (m/s)
V_max       = 24.0;                  % Maximum airspeed ceiling (m/s)
V_cruise    = 16.0;                  % Centered departure/arrival cruise speed (m/s)
phi_max     = deg2rad(42.0);         % Maximum coordinated bank angle (rad)
phi_dot_max = deg2rad(35.0);         % Maximum physical roll rate (rad/s)
gamma_max   = deg2rad(25.0);         % Maximum climb/dive flight-path angle (rad)
a_lat_max   = g_acc * tan(phi_max);  % Max centripetal acceleration (~8.83 m/s^2)
R_min       = V_min^2 / a_lat_max;   % Minimum turning radius at V_min (~16.3 m)

% Boundary Positions (m)
inicios   = [  0,   0,  25; 
               0, 100,  25;
             100,   0,  25];

objetivos = [100, 100, 100; 
             100,   0, 100;
               0, 100, 100];

% Urban Skyscrapers & Buildings: [x_min, x_max, y_min, y_max, z_min, z_max]
buildings = [
    41.0, 59.0, 41.0, 59.0, 0.0, 115.0;  % B1: Central Landmark Skyscraper (115 m)
     8.0, 23.0, 36.0, 64.0, 0.0,  75.0;  % B2: West Mid-Rise Tower (75 m)
    77.0, 92.0, 36.0, 64.0, 0.0,  92.0;  % B3: East High-Rise Tower (92 m)
    36.0, 64.0,  8.0, 23.0, 0.0,  42.0;  % B4: South Low-Rise Podium (42 m)
    36.0, 64.0, 77.0, 92.0, 0.0,  80.0;  % B5: North Residential Tower (80 m)
    76.0, 90.0, 76.0, 90.0, 0.0,  60.0;  % B6: NE Plaza Building (60 m)
    10.0, 24.0, 10.0, 24.0, 0.0,  38.0   % B7: SW Corner Block (38 m)
];

marge_obs  =  5.0;  % Hard physical facade/rooftop safety clearance (m)
z_floor    = 10.0;  % Minimum safe flight altitude above street level (m)
d_safe     = 12.0;  % Hard inter-UAV wake/collision separation limit (m)

% Okabe-Ito Colorblind-Safe Scientific Palette
colores = [
    0.00, 0.45, 0.70;  % UAV 1: Deep Blue
    0.84, 0.37, 0.00;  % UAV 2: Vermilion
    0.00, 0.62, 0.45   % UAV 3: Bluish Green
];

%% 2. Exact Quintic B-Spline Basis & Analytical Derivative Operators
[B0, B1, B2, B3, B4] = build_exact_quintic_bspline_ops(num_spins, num_eval, T_total);
ops_eval = struct('B0T', B0', 'B1T', B1', 'B2T', B2', 'B3T', B3', 'B4T', B4');

% Coarse grid operators for fast Phase 1 Annealing
num_eval_coarse = 90;
[Bc0, Bc1, Bc2, Bc3, Bc4] = build_exact_quintic_bspline_ops(num_spins, num_eval_coarse, T_total);
ops_coarse = struct('B0T', Bc0', 'B1T', Bc1', 'B2T', Bc2', 'B3T', Bc3', 'B4T', Bc4');

% Smooth Non-Local Eigenmode Basis strictly on interior free nodes 4:(num_spins-3)
free_idx = 4:(num_spins - 3);
n_free   = length(free_idx);
modes    = zeros(3, num_spins);
for m = 1:3
    modes(m, free_idx) = sin(m * pi * (1:n_free) / (n_free + 1));
end

%% 3. Initialize Multi-Replica Heisenberg Spin Chains (Wide-Radius Avenues)
num_rep  = 6;
T_ladder = logspace(log10(0.10), log10(35.0), num_rep);
Sx_rep   = zeros(num_drones, num_spins, num_rep);
Sy_rep   = zeros(num_drones, num_spins, num_rep);
Sz_rep   = zeros(num_drones, num_spins, num_rep);

t_wp = [0, 0.34, 0.68, 1.0];
t_cp = linspace(0, 1, num_spins);

% Wide-radius obstacle-free avenue corridors + staggered altitudes:
% Keeps wall clearance > 6.5 m, bank angle < 30 deg, and inter-UAV separation > 14 m
wp1 = [  0,   0, 25;  29.5, 30.5, 50;  30.5, 69.5, 80; 100, 100, 100];
wp2 = [  0, 100, 25;  69.5, 70.5, 42;  70.5, 29.5, 72; 100,   0, 100];
wp3 = [100,   0, 25;  69.5, 29.5, 62;  29.5, 30.5, 88;   0, 100, 100];
wps_all = {wp1, wp2, wp3};

% Exact knot spacing for clamped quintic B-spline (p = 5)
deg   = 5;
knots = [zeros(1, deg), linspace(0, 1, num_spins - deg + 1), ones(1, deg)];
dt_k0 = (knots(deg + 2) - knots(2)) * T_total / deg;
dt_k1 = (knots(deg + 3) - knots(3)) * T_total / deg;
dt_ke = (knots(end - 1) - knots(end - deg - 1)) * T_total / deg;
dt_kp = (knots(end - 2) - knots(end - deg - 2)) * T_total / deg;

Sx0 = zeros(num_drones, num_spins);
Sy0 = zeros(num_drones, num_spins);
Sz0 = zeros(num_drones, num_spins);

for d = 1:num_drones
    wp = wps_all{d};
    Sx0(d, :) = makima(t_wp, wp(:, 1), t_cp);
    Sy0(d, :) = makima(t_wp, wp(:, 2), t_cp);
    Sz0(d, :) = makima(t_wp, wp(:, 3), t_cp);
    
    v_start = wp(2, :) - wp(1, :);
    v_start = V_cruise * (v_start / norm(v_start));
    v_end   = wp(4, :) - wp(3, :);
    v_end   = V_cruise * (v_end / norm(v_end));
    
    % Exact 3-node clamping: r(0)=p0, v(0)=v_start, a(0)=0 => phi(0)=0
    c1 = inicios(d, :);
    c2 = c1 + dt_k0 * v_start;
    c3 = c2 + dt_k1 * v_start;
    Sx0(d, 1:3) = [c1(1), c2(1), c3(1)];
    Sy0(d, 1:3) = [c1(2), c2(2), c3(2)];
    Sz0(d, 1:3) = [c1(3), c2(3), c3(3)];
    
    % Exact 3-node clamping: r(T)=pf, v(T)=v_end, a(T)=0 => phi(T)=0
    cM   = objetivos(d, :);
    cMm1 = cM   - dt_ke * v_end;
    cMm2 = cMm1 - dt_kp * v_end;
    Sx0(d, end-2:end) = [cMm2(1), cMm1(1), cM(1)];
    Sy0(d, end-2:end) = [cMm2(2), cMm1(2), cM(2)];
    Sz0(d, end-2:end) = [cMm2(3), cMm1(3), cM(3)];
end

for r = 1:num_rep
    Sx_rep(:, :, r) = Sx0;
    Sy_rep(:, :, r) = Sy0;
    Sz_rep(:, :, r) = Sz0;
end

%% 4. Parallel-Tempering Heisenberg Annealing + Quartic Envelope Barriers
% Internal safety buffers keep all 6 panels strictly between dashed limits
params.V_min       = V_min + 1.00;          % 13.00 m/s internal floor (> 12.0 m/s stall)
params.V_max       = V_max - 1.00;          % 23.00 m/s internal ceiling (< 24.0 m/s ceiling)
params.phi_lim     = deg2rad(33.0);         % 33 deg internal bank cap (< 42 deg hard limit)
params.phi_dot_max = deg2rad(25.0);         % 25 deg/s internal roll-rate cap (< 35 deg/s)
params.gamma_max   = deg2rad(22.0);         % 22 deg climb limit (< 25 deg)
params.marge_obs   = marge_obs + 0.75;      % 5.75 m internal wall buffer (>= 5.0 m continuously)
params.z_floor     = z_floor + 1.00;        % 11.00 m internal floor (>= 10.0 m)
params.d_safe      = d_safe + 1.00;         % 13.00 m internal UAV buffer (>= 12.0 m)

params.J_vel       = 0.02;
params.J_acc       = 1.00;
params.J_jrk       = 2.50;
params.J_snp       = 4.00;
params.w_vel       = 900.0;
params.w_bank      = 950.0;
params.w_roll_rate = 300.0;
params.w_climb     = 450.0;

num_bldg          = size(buildings, 1);
alm_c.lambda_obs  = zeros(num_drones, num_eval_coarse, num_bldg);
alm_c.lambda_z    = zeros(num_drones, num_eval_coarse);
alm_c.lambda_uav  = zeros(num_drones, num_drones, num_eval_coarse);
alm_c.rho_obs     = 400.0;
alm_c.rho_uav     = 350.0;

E_rep = zeros(1, num_rep);
for r = 1:num_rep
    E_rep(r) = eval_heisenberg_hamiltonian(Sx_rep(:,:,r), Sy_rep(:,:,r), Sz_rep(:,:,r), ...
                                           ops_coarse, buildings, params, alm_c);
end

tic;
fprintf('Phase 1: Parallel-Tempering Heisenberg Annealing (R=%d replicas)...\n', num_rep);
num_epochs     = 14;
sweeps_per_ep  = 180;
exchange_count = 0;
exchange_tries = 0;

for epoch = 1:num_epochs
    cool_factor = 0.85^(epoch - 1);
    T_curr      = T_ladder * cool_factor;
    Gamma_q     = 1.2 * cool_factor;
    
    for sweep = 1:sweeps_per_ep
        for r = 1:num_rep
            T_r   = T_curr(r);
            sigma = 1.3 * sqrt(T_r / 35.0) + 0.02;
            
            d_idx  = randi(num_drones);
            Sx_c   = Sx_rep(:, :, r);
            Sy_c   = Sy_rep(:, :, r);
            Sz_c   = Sz_rep(:, :, r);
            Sx_try = Sx_c; Sy_try = Sy_c; Sz_try = Sz_c;
            
            if rand() < 0.45
                m_idx = randi(3);
                amp   = sigma * 0.75;
                Sx_try(d_idx, free_idx) = Sx_c(d_idx, free_idx) + randn() * amp * modes(m_idx, free_idx);
                Sy_try(d_idx, free_idx) = Sy_c(d_idx, free_idx) + randn() * amp * modes(m_idx, free_idx);
                Sz_try(d_idx, free_idx) = Sz_c(d_idx, free_idx) + randn() * amp * modes(m_idx, free_idx);
            else
                s_idx = free_idx(randi(n_free));
                kick  = sigma * randn(1, 3) + (rand() < 0.15) * Gamma_q * randn(1, 3);
                Sx_try(d_idx, s_idx) = Sx_c(d_idx, s_idx) + kick(1);
                Sy_try(d_idx, s_idx) = Sy_c(d_idx, s_idx) + kick(2);
                Sz_try(d_idx, s_idx) = Sz_c(d_idx, s_idx) + kick(3);
            end
            
            % Monotonic Obstacle Clearance Gate (Vectorized across all buildings)
            Xd_old = Sx_c(d_idx, :) * ops_coarse.B0T;
            Yd_old = Sy_c(d_idx, :) * ops_coarse.B0T;
            Zd_old = Sz_c(d_idx, :) * ops_coarse.B0T;
            Xd_new = Sx_try(d_idx, :) * ops_coarse.B0T;
            Yd_new = Sy_try(d_idx, :) * ops_coarse.B0T;
            Zd_new = Sz_try(d_idx, :) * ops_coarse.B0T;
            if any(Zd_new < z_floor + 1.0), continue; end
            
            sdf_old_min = min(compute_all_boxes_sdf(Xd_old, Yd_old, Zd_old, buildings), [], 'all');
            sdf_new_min = min(compute_all_boxes_sdf(Xd_new, Yd_new, Zd_new, buildings), [], 'all');
            if sdf_new_min < min(marge_obs + 0.35, sdf_old_min - 1e-4)
                continue;
            end
            
            E_try = eval_heisenberg_hamiltonian(Sx_try, Sy_try, Sz_try, ops_coarse, buildings, params, alm_c);
            dE    = E_try - E_rep(r);
            if dE <= 0 || rand() < exp(-dE / T_r)
                Sx_rep(:, :, r) = Sx_try;
                Sy_rep(:, :, r) = Sy_try;
                Sz_rep(:, :, r) = Sz_try;
                E_rep(r)        = E_try;
            end
        end
        
        if mod(sweep, 5) == 0
            r1 = randi(num_rep - 1);
            r2 = r1 + 1;
            exchange_tries = exchange_tries + 1;
            delta_beta = (1.0 / T_curr(r1)) - (1.0 / T_curr(r2));
            delta_E    = E_rep(r2) - E_rep(r1);
            if delta_beta * delta_E >= 0 || rand() < exp(delta_beta * delta_E)
                tmp_x = Sx_rep(:,:,r1); Sx_rep(:,:,r1) = Sx_rep(:,:,r2); Sx_rep(:,:,r2) = tmp_x;
                tmp_y = Sy_rep(:,:,r1); Sy_rep(:,:,r1) = Sy_rep(:,:,r2); Sy_rep(:,:,r2) = tmp_y;
                tmp_z = Sz_rep(:,:,r1); Sz_rep(:,:,r1) = Sz_rep(:,:,r2); Sz_rep(:,:,r2) = tmp_z;
                tmp_e = E_rep(r1);      E_rep(r1)      = E_rep(r2);      E_rep(r2)      = tmp_e;
                exchange_count = exchange_count + 1;
            end
        end
    end
    
    [alm_c, max_obs_viol, max_uav_viol] = update_heisenberg_alm( ...
        Sx_rep(:,:,1), Sy_rep(:,:,1), Sz_rep(:,:,1), ops_coarse, buildings, params, alm_c);
    
    for r = 1:num_rep
        E_rep(r) = eval_heisenberg_hamiltonian(Sx_rep(:,:,r), Sy_rep(:,:,r), Sz_rep(:,:,r), ...
                                               ops_coarse, buildings, params, alm_c);
    end
    
    if mod(epoch, 4) == 0 || epoch == num_epochs
        fprintf('  Epoch %2d/%2d | T_0=%.4f | Max Obs Viol=%.3f m | Max UAV Viol=%.3f m | Swap Rate=%.1f%%\n', ...
                epoch, num_epochs, T_curr(1), max_obs_viol, max_uav_viol, 100*exchange_count/max(1,exchange_tries));
    end
end

%% 5. Fast Vectorized Nesterov ALM Ground-State Polish (Zero Residual Safety Violations)
fprintf('Phase 2: Vectorized Nesterov ALM Ground-State Polish...\n');
Sx_best = Sx_rep(:, :, 1);
Sy_best = Sy_rep(:, :, 1);
Sz_best = Sz_rep(:, :, 1);

% Initialize dense ALM multipliers from converged Phase 1 state
alm.lambda_obs = zeros(num_drones, num_eval, num_bldg);
alm.lambda_z   = zeros(num_drones, num_eval);
alm.lambda_uav = zeros(num_drones, num_drones, num_eval);
alm.rho_obs    = alm_c.rho_obs;
alm.rho_uav    = alm_c.rho_uav;
[alm, ~, ~]    = update_heisenberg_alm(Sx_best, Sy_best, Sz_best, ops_eval, buildings, params, alm);

base_lr  = 2.2e-4;
momentum = 0.85;
max_step = 0.22;
eps_fd   = 1e-5;

B0T = ops_eval.B0T; B1T = ops_eval.B1T; B2T = ops_eval.B2T;
B3T = ops_eval.B3T; B4T = ops_eval.B4T;

for outer = 1:12
    vx_m = zeros(size(Sx_best)); vy_m = zeros(size(Sy_best)); vz_m = zeros(size(Sz_best));
    lr   = base_lr;
    for iter = 1:500
        Sxl = Sx_best + momentum * vx_m;
        Syl = Sy_best + momentum * vy_m;
        Szl = Sz_best + momentum * vz_m;
        
        E_curr = eval_heisenberg_hamiltonian(Sxl, Syl, Szl, ops_eval, buildings, params, alm);
        gx = zeros(size(Sx_best)); gy = zeros(size(Sy_best)); gz = zeros(size(Sz_best));
        
        % Precompute unperturbed trajectories for pairwise separation
        X0 = Sxl * B0T; Y0 = Syl * B0T; Z0 = Szl * B0T;
        
        for d = 1:num_drones
            batch_x = repmat(Sxl(d, :), 2 * n_free, 1);
            batch_y = repmat(Syl(d, :), 2 * n_free, 1);
            batch_z = repmat(Szl(d, :), 2 * n_free, 1);
            for k = 1:n_free
                s = free_idx(k);
                batch_x(2*k - 1, s) = batch_x(2*k - 1, s) + eps_fd;
                batch_x(2*k,     s) = batch_x(2*k,     s) - eps_fd;
                batch_y(2*k - 1, s) = batch_y(2*k - 1, s) + eps_fd;
                batch_y(2*k,     s) = batch_y(2*k,     s) - eps_fd;
                batch_z(2*k - 1, s) = batch_z(2*k - 1, s) + eps_fd;
                batch_z(2*k,     s) = batch_z(2*k,     s) - eps_fd;
            end
            
            base_x = repmat(Sxl(d, :), 2 * n_free, 1);
            base_y = repmat(Syl(d, :), 2 * n_free, 1);
            base_z = repmat(Szl(d, :), 2 * n_free, 1);
            
            Ex_b = eval_single_drone_batch(batch_x, base_y, base_z, d, X0, Y0, Z0, B0T, B1T, B2T, B3T, B4T, buildings, params, alm);
            Ey_b = eval_single_drone_batch(base_x, batch_y, base_z, d, X0, Y0, Z0, B0T, B1T, B2T, B3T, B4T, buildings, params, alm);
            Ez_b = eval_single_drone_batch(base_x, base_y, batch_z, d, X0, Y0, Z0, B0T, B1T, B2T, B3T, B4T, buildings, params, alm);
            
            gx(d, free_idx) = (Ex_b(1:2:end) - Ex_b(2:2:end))' / (2 * eps_fd);
            gy(d, free_idx) = (Ey_b(1:2:end) - Ey_b(2:2:end))' / (2 * eps_fd);
            gz(d, free_idx) = (Ez_b(1:2:end) - Ez_b(2:2:end))' / (2 * eps_fd);
        end
        
        step_ok = false;
        for bt = 1:6
            vx_t = max(-max_step, min(max_step, momentum * vx_m - lr * gx));
            vy_t = max(-max_step, min(max_step, momentum * vy_m - lr * gy));
            vz_t = max(-max_step, min(max_step, momentum * vz_m - lr * gz));
            E_next = eval_heisenberg_hamiltonian(Sx_best + vx_t, Sy_best + vy_t, Sz_best + vz_t, ...
                                                 ops_eval, buildings, params, alm);
            if E_next <= E_curr + 1e-3
                vx_m = vx_t; vy_m = vy_t; vz_m = vz_t;
                step_ok = true;
                break;
            else
                lr = lr * 0.5;
                vx_m = 0.5 * vx_m; vy_m = 0.5 * vy_m; vz_m = 0.5 * vz_m;
            end
        end
        if step_ok
            Sx_best = Sx_best + vx_m;
            Sy_best = Sy_best + vy_m;
            Sz_best = Sz_best + vz_m;
            lr = min(base_lr, lr * 1.05);
            if max(abs([vx_m(:); vy_m(:); vz_m(:)])) < 1e-6
                break;
            end
        end
    end
    [alm, max_obs_viol, max_uav_viol] = update_heisenberg_alm(Sx_best, Sy_best, Sz_best, ops_eval, buildings, params, alm);
    base_lr = base_lr * 0.88;
end
E_best = eval_heisenberg_hamiltonian(Sx_best, Sy_best, Sz_best, ops_eval, buildings, params, alm);
fprintf('Ground State converged in %.3f s | Final Energy: %.4f | Obs Viol: %.4f m | UAV Viol: %.4f m\n', ...
        toc, E_best, max_obs_viol, max_uav_viol);

%% 6. Exact Analytical C^4 Spline Evaluation & Fixed-Wing Telemetry Audit
num_dense = round(30 * T_total); % 30 FPS over T_total seconds
time_vec  = linspace(0, T_total, num_dense);
dt        = time_vec(2) - time_vec(1);

[Bd0, Bd1, Bd2, Bd3, ~] = build_exact_quintic_bspline_ops(num_spins, num_dense, T_total);

Xs      = Sx_best * Bd0'; Ys      = Sy_best * Bd0'; Zs      = Sz_best * Bd0';
vx_full = Sx_best * Bd1'; vy_full = Sy_best * Bd1'; vz_full = Sz_best * Bd1';
ax_full = Sx_best * Bd2'; ay_full = Sy_best * Bd2'; az_full = Sz_best * Bd2';
jx_full = Sx_best * Bd3'; jy_full = Sy_best * Bd3'; jz_full = Sz_best * Bd3';

vel = sqrt(vx_full.^2 + vy_full.^2 + vz_full.^2);
acc = sqrt(ax_full.^2 + ay_full.^2 + az_full.^2);
jrk = sqrt(jx_full.^2 + jy_full.^2 + jz_full.^2);

v_cross_a_x = vy_full .* az_full - vz_full .* ay_full;
v_cross_a_y = vz_full .* ax_full - vx_full .* az_full;
v_cross_a_z = vx_full .* ay_full - vy_full .* ax_full;
v_cross_a_norm = sqrt(v_cross_a_x.^2 + v_cross_a_y.^2 + v_cross_a_z.^2);

kappa_profile = v_cross_a_norm ./ max(vel.^3, 1e-6);
R_turn_min    = 1.0 / max(kappa_profile(:));

T_history   = zeros(4, 4, num_drones, num_dense);
phi_history = zeros(num_drones, num_dense);
for d = 1:num_drones
    [T_history(:, :, d, :), phi_history(d, :)] = compute_smooth_fixedwing_attitude( ...
        [Xs(d,:); Ys(d,:); Zs(d,:)], ...
        [vx_full(d,:); vy_full(d,:); vz_full(d,:)], ...
        [ax_full(d,:); ay_full(d,:); az_full(d,:)], dt, 0.0);
end

min_dist_bldg = min(compute_all_boxes_sdf(Xs, Ys, Zs, buildings), [], 3);

fprintf('Fixed-Wing Aerodynamic & Skyscraper Safety Audit:\n');
fprintf('  Min Wall Clearance : %.2f m (Required >= %.1f m | Collision-Free: %s)\n', ...
        min(min_dist_bldg(:)), marge_obs, string(min(min_dist_bldg(:)) >= marge_obs));
fprintf('  Airspeed Range     : [%.2f, %.2f] m/s (Stall V_min = %.1f m/s, V_max = %.1f m/s)\n', ...
        min(vel(:)), max(vel(:)), V_min, V_max);
fprintf('  Min Turning Radius : %.2f m (Limit R_min = %.2f m) | Max Bank: %.1f deg | Max Roll Rate: %.1f deg/s\n', ...
        R_turn_min, R_min, rad2deg(max(abs(phi_history(:)))), rad2deg(max(abs(gradient(phi_history, dt)), [], 'all')));

%% 7. PUBLICATION FIGURE 1: Composite 3D Isometric + 2D Top-Down Plan View
fig1 = figure('Name', 'Fig 1: Publication Urban Fixed-Wing Trajectories', ...
              'Color', 'w', 'Units', 'inches', 'Position', [0.5, 1.0, 11.8, 5.0]);

tl1 = tiledlayout(fig1, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

% --- PANEL (a): 3D Isometric Perspective with Skyscrapers & Fixed-Wing UAVs ---
ax3d = nexttile(tl1, [1, 2]);
hold(ax3d, 'on');

draw_urban_ground(ax3d, buildings, marge_obs);

for b = 1:size(buildings, 1)
    b_box = buildings(b, :);
    disp_b = '';
    if b == 1, disp_b = 'Urban skyscrapers ($B_1$--$B_7$)'; end
    draw_skyscraper(ax3d, b_box, disp_b);
    
    if b_box(6) >= 75.0
        lbl = sprintf('$B_%d$ (%.0f\\,m)', b, b_box(6));
    else
        lbl = sprintf('$B_%d$', b);
    end
    text(ax3d, 0.5*(b_box(1)+b_box(2)), 0.5*(b_box(3)+b_box(4)), b_box(6) + 4.2, ...
         lbl, 'Interpreter', 'latex', 'FontSize', 8.2, ...
         'Color', [0.22 0.25 0.30], 'HorizontalAlignment', 'center');
end

drop_indices  = round([0.25, 0.50, 0.75] * num_dense);
arrow_indices = round([0.28, 0.72] * num_dense);
uav_snap_idx  = round(0.50 * num_dense);

for d = 1:num_drones
    col = colores(d, :);
    
    plot3(ax3d, Xs(d, :), Ys(d, :), 0.25 * ones(size(Zs(d, :))), ':', ...
          'Color', [col, 0.45], 'LineWidth', 1.1, 'HandleVisibility', 'off');
      
    for idx = drop_indices
        plot3(ax3d, [Xs(d,idx) Xs(d,idx)], [Ys(d,idx) Ys(d,idx)], [0.25 Zs(d,idx)], '-', ...
              'Color', [col, 0.25], 'LineWidth', 0.8, 'HandleVisibility', 'off');
        plot3(ax3d, Xs(d,idx), Ys(d,idx), 0.25, '.', 'Color', col, 'MarkerSize', 7, 'HandleVisibility', 'off');
    end
    
    plot3(ax3d, Xs(d, :), Ys(d, :), Zs(d, :), '-', 'Color', col, 'LineWidth', 2.4, ...
          'DisplayName', sprintf('$\\mathrm{UAV}_%d$ trajectory', d));
      
    for idx = arrow_indices
        u_dir = [vx_full(d, idx), vy_full(d, idx), vz_full(d, idx)];
        u_dir = u_dir / (norm(u_dir) + 1e-8) * 8.5;
        quiver3(ax3d, Xs(d, idx), Ys(d, idx), Zs(d, idx), u_dir(1), u_dir(2), u_dir(3), 0, ...
                'Color', col, 'LineWidth', 1.7, 'MaxHeadSize', 0.85, 'HandleVisibility', 'off');
    end
    
    h_fw3d = create_fixedwing_model(ax3d, col, 11.5);
    set(h_fw3d, 'Matrix', T_history(:, :, d, uav_snap_idx));
    
    plot3(ax3d, inicios(d,1), inicios(d,2), inicios(d,3), 'o', ...
          'MarkerFaceColor', col, 'MarkerEdgeColor', 'w', 'LineWidth', 1.0, 'MarkerSize', 7.5, 'HandleVisibility', 'off');
    plot3(ax3d, objetivos(d,1), objetivos(d,2), objetivos(d,3), 'p', ...
          'MarkerFaceColor', col, 'MarkerEdgeColor', 'k', 'LineWidth', 0.8, 'MarkerSize', 10.5, 'HandleVisibility', 'off');
      
    text(ax3d, inicios(d,1), inicios(d,2), inicios(d,3) - 7.8, sprintf('$\\mathbf{p}_{%d,0}$', d), ...
         'Interpreter', 'latex', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', col, 'HorizontalAlignment', 'center');
    text(ax3d, objetivos(d,1), objetivos(d,2), objetivos(d,3) + 7.8, sprintf('$\\mathbf{p}_{%d,f}$', d), ...
         'Interpreter', 'latex', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', col, 'HorizontalAlignment', 'center');
end

plot3(ax3d, nan, nan, nan, '--', 'Color', [0.75 0.35 0.30], 'LineWidth', 1.0, ...
      'DisplayName', sprintf('Safety margin ($d_{\\mathrm{buf}} = %.1f$\\,m)', marge_obs));
plot3(ax3d, nan, nan, nan, 'o', 'MarkerFaceColor', [0.3 0.3 0.3], 'MarkerEdgeColor', 'w', 'MarkerSize', 7, ...
      'DisplayName', 'Initial state ($\mathbf{p}_{i,0}$)');
plot3(ax3d, nan, nan, nan, 'p', 'MarkerFaceColor', [0.3 0.3 0.3], 'MarkerEdgeColor', 'k', 'MarkerSize', 9.5, ...
      'DisplayName', 'Target state ($\mathbf{p}_{i,f}$)');

view(ax3d, 38, 27);
axis(ax3d, 'equal');
xlim(ax3d, [-15, 115]); ylim(ax3d, [-15, 115]); zlim(ax3d, [0, 130]);
grid(ax3d, 'on');
style_journal_axes(ax3d);
xlabel(ax3d, '$x$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
ylabel(ax3d, '$y$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
zlabel(ax3d, '$z$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
text(ax3d, -12, 112, 126, sprintf('\\textbf{(a)} 3D Isometric Trajectory ($t=%.2f\\,\\mathrm{s}$ pose)', time_vec(uav_snap_idx)), ...
     'Interpreter', 'latex', 'FontSize', 10.5);

% --- PANEL (b): Top-Down (X-Y) Plan View with Swept-Wing Planform Glyphs ---
ax2d = nexttile(tl1, 3);
hold(ax2d, 'on');

for b = 1:size(buildings, 1)
    b_box = buildings(b, :);
    buf_rect = [b_box(1)-marge_obs, b_box(3)-marge_obs, ...
                (b_box(2)-b_box(1))+2*marge_obs, (b_box(4)-b_box(3))+2*marge_obs];
    rectangle(ax2d, 'Position', buf_rect, 'FaceColor', [0.96 0.91 0.90], ...
              'EdgeColor', [0.75 0.35 0.30], 'LineStyle', '--', 'LineWidth', 0.75);
          
    bld_rect = [b_box(1), b_box(3), b_box(2)-b_box(1), b_box(4)-b_box(3)];
    rectangle(ax2d, 'Position', bld_rect, 'FaceColor', [0.85 0.87 0.90], ...
              'EdgeColor', [0.28 0.32 0.38], 'LineWidth', 0.95);
          
    if b_box(6) >= 75.0
        dx_c = 0.16 * (b_box(2) - b_box(1));
        dy_c = 0.16 * (b_box(4) - b_box(3));
        crn_rect = [b_box(1)+dx_c, b_box(3)+dy_c, (b_box(2)-b_box(1))-2*dx_c, (b_box(4)-b_box(3))-2*dy_c];
        rectangle(ax2d, 'Position', crn_rect, 'FaceColor', [0.92 0.94 0.96], ...
                  'EdgeColor', [0.45 0.48 0.54], 'LineWidth', 0.6);
    end
          
    text(ax2d, 0.5*(b_box(1)+b_box(2)), 0.5*(b_box(3)+b_box(4)), sprintf('$B_%d$', b), ...
         'Interpreter', 'latex', 'FontSize', 8.5, 'Color', [0.18 0.20 0.24], 'HorizontalAlignment', 'center');
end

sync_idx = round(linspace(1, num_dense, 6));
for d = 1:num_drones
    col = colores(d, :);
    plot(ax2d, Xs(d, :), Ys(d, :), '-', 'Color', col, 'LineWidth', 2.2);
    plot(ax2d, Xs(d, sync_idx(2:end-1)), Ys(d, sync_idx(2:end-1)), 'o', ...
         'MarkerFaceColor', 'w', 'MarkerEdgeColor', col, 'LineWidth', 1.2, 'MarkerSize', 4.2);
     
    yaw_snap = atan2(vy_full(d, uav_snap_idx), vx_full(d, uav_snap_idx));
    draw_fixedwing_2d(ax2d, Xs(d, uav_snap_idx), Ys(d, uav_snap_idx), yaw_snap, col, 6.5);
    
    plot(ax2d, inicios(d,1), inicios(d,2), 'o', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'w', 'MarkerSize', 6.5);
    plot(ax2d, objetivos(d,1), objetivos(d,2), 'p', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'k', 'MarkerSize', 9.5);
end

axis(ax2d, 'equal');
xlim(ax2d, [-12, 112]); ylim(ax2d, [-12, 112]);
grid(ax2d, 'on'); box(ax2d, 'on');
style_journal_axes(ax2d);
xlabel(ax2d, '$x$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
ylabel(ax2d, '$y$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
title(ax2d, '\textbf{(b)} Top-Down Plan View ($x$--$y$)', 'Interpreter', 'latex', 'FontSize', 10.5, 'FontWeight', 'normal');

lgd1 = legend(ax3d, 'Orientation', 'horizontal', 'NumColumns', 4, ...
              'Interpreter', 'latex', 'FontSize', 9.0, 'Box', 'off');
lgd1.Layout.Tile = 'north';

%% 8. PUBLICATION FIGURE 2: 6-Panel Aerodynamic, Kinematic & Safety Telemetry Dashboard
fig2 = figure('Name', 'Fig 2: Publication Fixed-Wing Aerodynamic & Safety Telemetry', ...
              'Color', 'w', 'Units', 'inches', 'Position', [1.0, 0.6, 9.2, 7.6]);

tl2 = tiledlayout(fig2, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
x_lbl = 0.98 * T_total;

% --- (a) Altitude Profile z(t) ---
h_ax_a = nexttile(tl2, 1); hold(h_ax_a, 'on');
patch(h_ax_a, [0 T_total T_total 0], [0 0 z_floor z_floor], [0.85 0.15 0.15], ...
      'FaceAlpha', 0.10, 'EdgeColor', 'none', 'HandleVisibility', 'off');
yline(h_ax_a, z_floor, 'r--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
for d = 1:num_drones
    plot(h_ax_a, time_vec, Zs(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, ...
         'DisplayName', sprintf('$\\mathrm{UAV}_%d$', d));
end
text(h_ax_a, x_lbl, z_floor + 3.5, sprintf('$z_{\\min} = %.0f\\ \\mathrm{m}$', z_floor), 'Interpreter', 'latex', ...
     'FontSize', 8.5, 'Color', [0.75 0.1 0.1], 'HorizontalAlignment', 'right');
xlim(h_ax_a, [0, T_total]); ylim(h_ax_a, [0, 115]);
ylabel(h_ax_a, 'Altitude $z$ (m)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_a, '(a)'); style_journal_axes(h_ax_a);

% --- (b) Airspeed ||v(t)|| with Stall Floor V_min & Max Speed V_max ---
h_ax_b = nexttile(tl2, 2); hold(h_ax_b, 'on');
patch(h_ax_b, [0 T_total T_total 0], [0 0 V_min V_min], [0.85 0.15 0.15], ...
      'FaceAlpha', 0.10, 'EdgeColor', 'none', 'HandleVisibility', 'off');
yline(h_ax_b, V_min, 'r--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
yline(h_ax_b, V_max, 'k:',  'LineWidth', 1.0, 'HandleVisibility', 'off');
for d = 1:num_drones
    plot(h_ax_b, time_vec, vel(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
end
text(h_ax_b, x_lbl, V_min - 1.4, sprintf('Stall $V_{\\min} = %.0f\\ \\mathrm{m/s}$', V_min), ...
     'Interpreter', 'latex', 'FontSize', 8.2, 'Color', [0.75 0.1 0.1], 'HorizontalAlignment', 'right');
text(h_ax_b, x_lbl, V_max + 1.1, sprintf('$V_{\\max} = %.0f\\ \\mathrm{m/s}$', V_max), ...
     'Interpreter', 'latex', 'FontSize', 8.2, 'Color', [0.2 0.2 0.2], 'HorizontalAlignment', 'right');
xlim(h_ax_b, [0, T_total]); ylim(h_ax_b, [0, V_max + 4]);
ylabel(h_ax_b, 'Airspeed $\|\mathbf{v}(t)\|$ ($\mathrm{m\cdot s^{-1}}$)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_b, '(b)'); style_journal_axes(h_ax_b);

% --- (c) Smooth Coordinated Bank Angle phi(t) vs Non-Holonomic Bank Limit ---
h_ax_c = nexttile(tl2, 3); hold(h_ax_c, 'on');
phi_deg_lim = rad2deg(phi_max);
yline(h_ax_c,  phi_deg_lim, 'r--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
yline(h_ax_c, -phi_deg_lim, 'r--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
for d = 1:num_drones
    plot(h_ax_c, time_vec, rad2deg(phi_history(d, :)), 'Color', colores(d,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
end
text(h_ax_c, x_lbl, phi_deg_lim - 5.5, sprintf('$\\phi_{\\max} = %.0f^\\circ$ ($R_{\\min} = %.1f\\,\\mathrm{m}$)', phi_deg_lim, R_min), ...
     'Interpreter', 'latex', 'FontSize', 8.2, 'Color', [0.75 0.1 0.1], 'HorizontalAlignment', 'right');
xlim(h_ax_c, [0, T_total]); ylim(h_ax_c, [-phi_deg_lim - 10, phi_deg_lim + 10]);
ylabel(h_ax_c, 'Bank Angle $\phi(t)$ (deg)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_c, '(c)'); style_journal_axes(h_ax_c);

% --- (d) Analytical Jerk Magnitude ||j(t)|| (Exact C^4 Verification) ---
h_ax_d = nexttile(tl2, 4); hold(h_ax_d, 'on');
for d = 1:num_drones
    plot(h_ax_d, time_vec, jrk(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
end
xlim(h_ax_d, [0, T_total]);
ylabel(h_ax_d, 'Jerk $\|\mathbf{j}(t)\|$ ($\mathrm{m\cdot s^{-3}}$)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_d, '(d)'); style_journal_axes(h_ax_d);

% --- (e) Inter-UAV Pairwise Separation d_ij(t) ---
h_ax_e = nexttile(tl2, 5); hold(h_ax_e, 'on');
patch(h_ax_e, [0 T_total T_total 0], [0 0 d_safe d_safe], [0.85 0.15 0.15], ...
      'FaceAlpha', 0.10, 'EdgeColor', 'none', 'HandleVisibility', 'off');
yline(h_ax_e, d_safe, 'r--', 'LineWidth', 1.1, 'HandleVisibility', 'off');

pair_styles = {'-', '--', '-.'};
pair_colors = [0.25 0.25 0.30; 0.45 0.35 0.65; 0.80 0.47 0.65];
pair_idx = 1;
min_inter_all = inf;

for d1 = 1:num_drones
    for d2 = d1+1:num_drones
        dist_inter = sqrt((Xs(d1,:) - Xs(d2,:)).^2 + (Ys(d1,:) - Ys(d2,:)).^2 + (Zs(d1,:) - Zs(d2,:)).^2);
        min_inter_all = min(min_inter_all, min(dist_inter));
        plot(h_ax_e, time_vec, dist_inter, 'LineStyle', pair_styles{pair_idx}, ...
             'Color', pair_colors(pair_idx,:), 'LineWidth', 1.7, ...
             'DisplayName', sprintf('$d_{%d%d}(t)$', d1, d2));
        pair_idx = pair_idx + 1;
    end
end
text(h_ax_e, x_lbl, d_safe - 3.5, sprintf('$d_{\\mathrm{safe}} = %.0f\\ \\mathrm{m}$ ($\\min = %.1f\\ \\mathrm{m}$)', d_safe, min_inter_all), ...
     'Interpreter', 'latex', 'FontSize', 8.5, 'Color', [0.75 0.1 0.1], 'HorizontalAlignment', 'right');
legend(h_ax_e, 'Location', 'northeast', 'Orientation', 'horizontal', ...
       'Interpreter', 'latex', 'FontSize', 8.5, 'Box', 'off');
xlim(h_ax_e, [0, T_total]); ylim(h_ax_e, [0, max(150, d_safe + 20)]);
xlabel(h_ax_e, 'Time $t$ (s)', 'Interpreter', 'latex', 'FontSize', 10);
ylabel(h_ax_e, 'Separation $d_{ij}$ (m)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_e, '(e)'); style_journal_axes(h_ax_e);

% --- (f) Nearest Building Surface Clearance d_obs(t) ---
h_ax_f = nexttile(tl2, 6); hold(h_ax_f, 'on');
patch(h_ax_f, [0 T_total T_total 0], [-2.5 -2.5 0 0], [0.85 0.15 0.15], ...
      'FaceAlpha', 0.14, 'EdgeColor', 'none', 'HandleVisibility', 'off');
patch(h_ax_f, [0 T_total T_total 0], [0 0 marge_obs marge_obs], [0.92 0.69 0.13], ...
      'FaceAlpha', 0.12, 'EdgeColor', 'none', 'HandleVisibility', 'off');
yline(h_ax_f, 0.0, 'r-', 'LineWidth', 1.1, 'HandleVisibility', 'off');
yline(h_ax_f, marge_obs, 'k--', 'LineWidth', 1.0, 'HandleVisibility', 'off');

for d = 1:num_drones
    plot(h_ax_f, time_vec, min_dist_bldg(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
end
min_bldg_all = min(min_dist_bldg(:));
text(h_ax_f, x_lbl, marge_obs + 2.2, sprintf('$d_{\\mathrm{buf}} = %.1f\\ \\mathrm{m}$ ($\\min = %.2f\\ \\mathrm{m}$)', marge_obs, min_bldg_all), ...
     'Interpreter', 'latex', 'FontSize', 8.5, 'Color', [0.2 0.2 0.2], 'HorizontalAlignment', 'right');
xlim(h_ax_f, [0, T_total]); ylim(h_ax_f, [-2.0, max(min_dist_bldg(:)) + 5.0]);
xlabel(h_ax_f, 'Time $t$ (s)', 'Interpreter', 'latex', 'FontSize', 10);
ylabel(h_ax_f, 'Wall Clearance $d_{\mathrm{obs}}$ (m)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_f, '(f)'); style_journal_axes(h_ax_f);

lgd2 = legend(h_ax_a, 'Orientation', 'horizontal', 'Interpreter', 'latex', 'FontSize', 9.5, 'Box', 'off');
lgd2.Layout.Tile = 'north';

%% 9. Export Camera-Ready Figures (Rasterized 600-DPI 3D PDF + Vector 2D PDF)
fprintf('Exporting journal figures (600 DPI PDF/PNG)...\n');
exportgraphics(fig1, 'Fig1_Urban_FixedWing_Trajectories.pdf', 'ContentType', 'image', 'Resolution', 600);
exportgraphics(fig1, 'Fig1_Urban_FixedWing_Trajectories.png', 'Resolution', 600);
exportgraphics(fig2, 'Fig2_Kinematic_Telemetry.pdf', 'ContentType', 'vector');
exportgraphics(fig2, 'Fig2_Kinematic_Telemetry.png', 'Resolution', 600);
fprintf('Publication figures saved: Fig1_Urban_FixedWing_Trajectories.pdf/.png & Fig2_Kinematic_Telemetry.pdf/.png\n');

%% 10. Supplementary Video Export with 3D Fixed-Wing Flight Attitude Dynamics
video_filename = 'Supp_Video_FixedWing_Urban_UAV.mp4';
video_writer   = VideoWriter(video_filename, 'MPEG-4');
video_writer.FrameRate = 30;
open(video_writer);

fig_vid = figure('Name', 'Supplementary Fixed-Wing Animation', 'Color', 'w', ...
                 'Units', 'pixels', 'Position', [60 60 960 700], 'Resize', 'off');
ax_v = axes(fig_vid); hold(ax_v, 'on');
draw_urban_ground(ax_v, buildings, marge_obs);
for b = 1:size(buildings, 1)
    draw_skyscraper(ax_v, buildings(b, :), '');
end
view(ax_v, 38, 27); axis(ax_v, 'equal');
xlim(ax_v, [-15, 115]); ylim(ax_v, [-15, 115]); zlim(ax_v, [0, 130]);
grid(ax_v, 'on'); style_journal_axes(ax_v);
xlabel(ax_v, '$x$ (m)', 'Interpreter', 'latex', 'FontSize', 11);
ylabel(ax_v, '$y$ (m)', 'Interpreter', 'latex', 'FontSize', 11);
zlabel(ax_v, '$z$ (m)', 'Interpreter', 'latex', 'FontSize', 11);

h_paths = gobjects(num_drones, 1);
h_shad  = gobjects(num_drones, 1);
h_uavs  = gobjects(num_drones, 1);

for d = 1:num_drones
    col = colores(d, :);
    h_shad(d)  = plot3(ax_v, nan, nan, nan, ':', 'Color', [col, 0.45], 'LineWidth', 1.1, 'HandleVisibility', 'off');
    h_paths(d) = plot3(ax_v, nan, nan, nan, '-', 'Color', col, 'LineWidth', 2.4, 'DisplayName', sprintf('$\\mathrm{UAV}_%d$', d));
    h_uavs(d)  = create_fixedwing_model(ax_v, col, 12.5);
    
    plot3(ax_v, inicios(d,1), inicios(d,2), inicios(d,3), 'o', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'w', 'MarkerSize', 6, 'HandleVisibility', 'off');
    plot3(ax_v, objetivos(d,1), objetivos(d,2), objetivos(d,3), 'p', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'k', 'MarkerSize', 10, 'HandleVisibility', 'off');
end
legend(ax_v, 'Location', 'northeast', 'Interpreter', 'latex', 'FontSize', 10, 'Box', 'off');
h_time = title(ax_v, '$t = 0.00\ \mathrm{s}$', 'Interpreter', 'latex', 'FontSize', 12);
drawnow;

for t = 1:num_dense
    for d = 1:num_drones
        set(h_shad(d),  'XData', Xs(d, 1:t), 'YData', Ys(d, 1:t), 'ZData', 0.25 * ones(1, t));
        set(h_paths(d), 'XData', Xs(d, 1:t), 'YData', Ys(d, 1:t), 'ZData', Zs(d, 1:t));
        set(h_uavs(d),  'Matrix', T_history(:, :, d, t));
    end
    set(h_time, 'String', sprintf('$t = %.2f\\ \\mathrm{s}$', time_vec(t)));
    drawnow;
    
    frame = getframe(fig_vid);
    if t == 1
        target_h = 2 * floor(size(frame.cdata, 1) / 2);
        target_w = 2 * floor(size(frame.cdata, 2) / 2);
    end
    if size(frame.cdata, 1) ~= target_h || size(frame.cdata, 2) ~= target_w
        r_idx = round(linspace(1, size(frame.cdata, 1), target_h));
        c_idx = round(linspace(1, size(frame.cdata, 2), target_w));
        frame.cdata = frame.cdata(r_idx, c_idx, :);
    end
    writeVideo(video_writer, frame);
end
close(video_writer);
fprintf('Video export complete: %s\n', video_filename);

%% 11. Helper Functions: Exact B-Spline Spin Operators, Heisenberg Hamiltonian & ALM
function [B0, B1, B2, B3, B4] = build_exact_quintic_bspline_ops(num_ctrl, num_samples, T_total)
    deg = 5;
    knots = [zeros(1, deg), linspace(0, 1, num_ctrl - deg + 1), ones(1, deg)];
    
    B0 = eval_bspline_basis(num_ctrl, deg, knots, num_samples);
    
    [D1, knots1] = bspline_deriv_matrix(num_ctrl, deg, knots);
    B_deg4 = eval_bspline_basis(num_ctrl - 1, deg - 1, knots1, num_samples);
    B1 = (B_deg4 * D1) / T_total;
    
    [D2, knots2] = bspline_deriv_matrix(num_ctrl - 1, deg - 1, knots1);
    B_deg3 = eval_bspline_basis(num_ctrl - 2, deg - 2, knots2, num_samples);
    B2 = (B_deg3 * D2 * D1) / (T_total^2);
    
    [D3, knots3] = bspline_deriv_matrix(num_ctrl - 2, deg - 2, knots2);
    B_deg2 = eval_bspline_basis(num_ctrl - 3, deg - 3, knots3, num_samples);
    B3 = (B_deg2 * D3 * D2 * D1) / (T_total^3);
    
    [D4, knots4] = bspline_deriv_matrix(num_ctrl - 3, deg - 3, knots3);
    B_deg1 = eval_bspline_basis(num_ctrl - 4, deg - 4, knots4, num_samples);
    B4 = (B_deg1 * D4 * D3 * D2 * D1) / (T_total^4);
end

function [D, knots_next] = bspline_deriv_matrix(n_ctrl, p, knots)
    D = zeros(n_ctrl - 1, n_ctrl);
    for i = 1:(n_ctrl - 1)
        denom = knots(i + p + 1) - knots(i + 1);
        if denom > 1e-12
            D(i, i)     = -p / denom;
            D(i, i + 1) =  p / denom;
        end
    end
    knots_next = knots(2:end-1);
end

function B = eval_bspline_basis(n_ctrl, deg, knots, num_samples)
    u = linspace(0, 1, num_samples);
    u(end) = 1.0 - 1e-12;
    
    N = zeros(num_samples, n_ctrl + deg);
    for i = 1:(n_ctrl + deg)
        N(:, i) = double(u >= knots(i) & u < knots(i+1))';
    end
    for p = 1:deg
        N_next = zeros(num_samples, n_ctrl + deg - p);
        for i = 1:(n_ctrl + deg - p)
            d1 = knots(i+p) - knots(i);
            d2 = knots(i+p+1) - knots(i+1);
            t1 = zeros(num_samples, 1);
            t2 = zeros(num_samples, 1);
            if d1 > 1e-12, t1 = ((u' - knots(i)) / d1) .* N(:, i); end
            if d2 > 1e-12, t2 = ((knots(i+p+1) - u') / d2) .* N(:, i+1); end
            N_next(:, i) = t1 + t2;
        end
        N = N_next;
    end
    B = N(:, 1:n_ctrl);
    B(end, :) = 0; B(end, end) = 1;
end

function H = eval_heisenberg_hamiltonian(Sx, Sy, Sz, ops, buildings, params, alm)
    K = size(Sx, 1);
    
    % Exact analytical kinematics
    X  = Sx * ops.B0T; Y  = Sy * ops.B0T; Z  = Sz * ops.B0T;
    vx = Sx * ops.B1T; vy = Sy * ops.B1T; vz = Sz * ops.B1T;
    ax = Sx * ops.B2T; ay = Sy * ops.B2T; az = Sz * ops.B2T;
    jx = Sx * ops.B3T; jy = Sy * ops.B3T; jz = Sz * ops.B3T;
    sx = Sx * ops.B4T; sy = Sy * ops.B4T; sz = Sz * ops.B4T;
    
    spd2 = vx.^2 + vy.^2 + vz.^2;
    spd  = sqrt(spd2) + 1e-8;
    vh   = hypot(vx, vy) + 1e-8;
    
    % 1. Multi-Range Heisenberg Spin-Exchange Energy (C^4 Smoothness)
    H_exch = params.J_vel * sum(spd2(:)) ...
           + params.J_acc * sum(ax(:).^2 + ay(:).^2 + az(:).^2) ...
           + params.J_jrk * sum(jx(:).^2 + jy(:).^2 + jz(:).^2) ...
           + params.J_snp * sum(sx(:).^2 + sy(:).^2 + sz(:).^2);
       
    % 2. Direct Coordinated-Turn Bank Angle phi(t) & Quartic Envelope Walls
    b1x = vx ./ spd; b1y = vy ./ spd; b1z = vz ./ spd;
    upx = -b1y; upy = b1x;
    up_norm = hypot(upx, upy) + 1e-8;
    upx = upx ./ up_norm; upy = upy ./ up_norm;
    uux = -b1z .* upy;
    uuy =  b1z .* upx;
    uuz =  b1x .* upy - b1y .* upx;
    
    f_lat  = ax .* upx + ay .* upy;
    f_norm = max(ax .* uux + ay .* uuy + (az + 9.81) .* uuz, 0.5);
    phi_est = atan2(abs(f_lat), f_norm);
    
    vcjx = vy .* jz - vz .* jy;
    vcjy = vz .* jx - vx .* jz;
    vcjz = vx .* jy - vy .* jx;
    phi_dot_est = sqrt(vcjx.^2 + vcjy.^2 + vcjz.^2) ./ (9.81 * spd);
    
    dv_lo = max(0, params.V_min - spd(:));
    dv_hi = max(0, spd(:) - params.V_max);
    dphi  = max(0, rad2deg(phi_est(:) - params.phi_lim));
    
    H_aero = params.w_vel       * sum(dv_lo.^2 + dv_hi.^2 + 4.0 * (dv_lo.^4 + dv_hi.^4)) ...
           + params.w_bank      * sum(dphi.^2 + 2.0 * dphi.^4) ...
           + params.w_roll_rate * sum(max(0, rad2deg(phi_dot_est(:) - params.phi_dot_max)).^2) ...
           + params.w_climb     * sum(max(0, abs(vz(:)) - vh(:) * tan(params.gamma_max)).^2);
       
    % 3. Adiabatic Augmented Lagrangian (ALM) Skyscraper & Inter-UAV Interaction
    sdf_all = compute_all_boxes_sdf(X, Y, Z, buildings);
    g_obs   = params.marge_obs - sdf_all;
    term    = max(0, alm.lambda_obs + alm.rho_obs * g_obs);
    H_alm   = (0.5 / alm.rho_obs) * sum(term(:).^2 - alm.lambda_obs(:).^2);
    
    g_z    = params.z_floor - Z;
    term_z = max(0, alm.lambda_z + alm.rho_obs * g_z);
    H_alm  = H_alm + (0.5 / alm.rho_obs) * sum(term_z(:).^2 - alm.lambda_z(:).^2);
    
    for d1 = 1:K
        for d2 = d1+1:K
            dist_u = sqrt((X(d1,:)-X(d2,:)).^2 + (Y(d1,:)-Y(d2,:)).^2 + (Z(d1,:)-Z(d2,:)).^2);
            g_u    = params.d_safe - dist_u;
            lam_u  = squeeze(alm.lambda_uav(d1, d2, :))';
            term_u = max(0, lam_u + alm.rho_uav * g_u);
            H_alm  = H_alm + (0.5 / alm.rho_uav) * sum(term_u.^2 - lam_u.^2);
        end
    end
    
    H = H_exch + H_aero + H_alm;
end

function H_batch = eval_single_drone_batch(Sx_b, Sy_b, Sz_b, d, X0, Y0, Z0, B0T, B1T, B2T, B3T, B4T, buildings, params, alm)
    X  = Sx_b * B0T; Y  = Sy_b * B0T; Z  = Sz_b * B0T;
    vx = Sx_b * B1T; vy = Sy_b * B1T; vz = Sz_b * B1T;
    ax = Sx_b * B2T; ay = Sy_b * B2T; az = Sz_b * B2T;
    jx = Sx_b * B3T; jy = Sy_b * B3T; jz = Sz_b * B3T;
    sx = Sx_b * B4T; sy = Sy_b * B4T; sz = Sz_b * B4T;

    spd2 = vx.^2 + vy.^2 + vz.^2;
    spd  = sqrt(spd2) + 1e-8;
    vh   = hypot(vx, vy) + 1e-8;

    H_exch = params.J_vel * sum(spd2, 2) ...
           + params.J_acc * sum(ax.^2 + ay.^2 + az.^2, 2) ...
           + params.J_jrk * sum(jx.^2 + jy.^2 + jz.^2, 2) ...
           + params.J_snp * sum(sx.^2 + sy.^2 + sz.^2, 2);

    b1x = vx ./ spd; b1y = vy ./ spd; b1z = vz ./ spd;
    upx = -b1y; upy = b1x;
    up_norm = hypot(upx, upy) + 1e-8;
    upx = upx ./ up_norm; upy = upy ./ up_norm;
    uux = -b1z .* upy;
    uuy =  b1z .* upx;
    uuz =  b1x .* upy - b1y .* upx;

    f_lat  = ax .* upx + ay .* upy;
    f_norm = max(ax .* uux + ay .* uuy + (az + 9.81) .* uuz, 0.5);
    phi_est = atan2(abs(f_lat), f_norm);

    vcjx = vy .* jz - vz .* jy;
    vcjy = vz .* jx - vx .* jz;
    vcjz = vx .* jy - vy .* jx;
    phi_dot_est = sqrt(vcjx.^2 + vcjy.^2 + vcjz.^2) ./ (9.81 * spd);

    dv_lo = max(0, params.V_min - spd);
    dv_hi = max(0, spd - params.V_max);
    dphi  = max(0, rad2deg(phi_est - params.phi_lim));

    H_aero = params.w_vel       * sum(dv_lo.^2 + dv_hi.^2 + 4.0 * (dv_lo.^4 + dv_hi.^4), 2) ...
           + params.w_bank      * sum(dphi.^2 + 2.0 * dphi.^4, 2) ...
           + params.w_roll_rate * sum(max(0, rad2deg(phi_dot_est - params.phi_dot_max)).^2, 2) ...
           + params.w_climb     * sum(max(0, abs(vz) - vh * tan(params.gamma_max)).^2, 2);

    sdf_all = compute_all_boxes_sdf(X, Y, Z, buildings);
    g_obs   = params.marge_obs - sdf_all;
    lam_obs = alm.lambda_obs(d, :, :);
    term    = max(0, lam_obs + alm.rho_obs * g_obs);
    H_alm   = (0.5 / alm.rho_obs) * sum(term.^2 - lam_obs.^2, [2, 3]);

    g_z    = params.z_floor - Z;
    lam_z  = alm.lambda_z(d, :);
    term_z = max(0, lam_z + alm.rho_obs * g_z);
    H_alm  = H_alm + (0.5 / alm.rho_obs) * sum(term_z.^2 - lam_z.^2, 2);

    for d_other = 1:size(X0, 1)
        if d_other == d, continue; end
        d1 = min(d, d_other); d2 = max(d, d_other);
        dist_u = sqrt((X - X0(d_other,:)).^2 + (Y - Y0(d_other,:)).^2 + (Z - Z0(d_other,:)).^2);
        g_u    = params.d_safe - dist_u;
        lam_u  = squeeze(alm.lambda_uav(d1, d2, :))';
        term_u = max(0, lam_u + alm.rho_uav * g_u);
        H_alm  = H_alm + (0.5 / alm.rho_uav) * sum(term_u.^2 - lam_u.^2, 2);
    end

    H_batch = H_exch + H_aero + H_alm;
end

function [alm, max_obs_viol, max_uav_viol] = update_heisenberg_alm(Sx, Sy, Sz, ops, buildings, params, alm)
    K = size(Sx, 1);
    X = Sx * ops.B0T; Y = Sy * ops.B0T; Z = Sz * ops.B0T;
    
    sdf_all      = compute_all_boxes_sdf(X, Y, Z, buildings);
    g_obs        = params.marge_obs - sdf_all;
    max_obs_viol = max(0, max(g_obs(:)));
    alm.lambda_obs = max(0, alm.lambda_obs + alm.rho_obs * g_obs);
    
    g_z          = params.z_floor - Z;
    max_obs_viol = max(max_obs_viol, max(0, max(g_z(:))));
    alm.lambda_z = max(0, alm.lambda_z + alm.rho_obs * g_z);
    
    max_uav_viol = 0;
    for d1 = 1:K
        for d2 = d1+1:K
            dist_u = sqrt((X(d1,:)-X(d2,:)).^2 + (Y(d1,:)-Y(d2,:)).^2 + (Z(d1,:)-Z(d2,:)).^2);
            g_u    = params.d_safe - dist_u;
            max_uav_viol = max(max_uav_viol, max(0, max(g_u)));
            lam_u  = squeeze(alm.lambda_uav(d1, d2, :))';
            alm.lambda_uav(d1, d2, :) = max(0, lam_u + alm.rho_uav * g_u);
        end
    end
    
    if max_obs_viol > 0.005
        alm.rho_obs = min(alm.rho_obs * 1.85, 22000.0);
    end
    if max_uav_viol > 0.005
        alm.rho_uav = min(alm.rho_uav * 1.85, 20000.0);
    end
end

function sdf = compute_all_boxes_sdf(X, Y, Z, buildings)
    cx = reshape(0.5 * (buildings(:,1) + buildings(:,2)), 1, 1, []);
    cy = reshape(0.5 * (buildings(:,3) + buildings(:,4)), 1, 1, []);
    cz = reshape(0.5 * (buildings(:,5) + buildings(:,6)), 1, 1, []);
    hx = reshape(0.5 * (buildings(:,2) - buildings(:,1)), 1, 1, []);
    hy = reshape(0.5 * (buildings(:,4) - buildings(:,3)), 1, 1, []);
    hz = reshape(0.5 * (buildings(:,6) - buildings(:,5)), 1, 1, []);

    qx = abs(X - cx) - hx;
    qy = abs(Y - cy) - hy;
    qz = abs(Z - cz) - hz;

    d_out = sqrt(max(qx, 0).^2 + max(qy, 0).^2 + max(qz, 0).^2);
    d_in  = min(max(qx, max(qy, qz)), 0);
    sdf   = d_out + d_in;
end

function [T_seq, phi_seq] = compute_smooth_fixedwing_attitude(pos_seq, vel_seq, acc_seq, dt, tau_roll)
    g = 9.81;
    N = size(pos_seq, 2);
    phi_raw = zeros(1, N);
    b1_seq  = zeros(3, N);
    up_seq  = zeros(3, N);
    uu_seq  = zeros(3, N);
    
    for t = 1:N
        vel = vel_seq(:, t);
        acc = acc_seq(:, t);
        v_norm = norm(vel);
        if v_norm < 1e-4
            b1 = [1; 0; 0];
        else
            b1 = vel / v_norm;
        end
        
        u_port = cross([0; 0; 1], b1);
        if norm(u_port) < 1e-5
            u_port = [0; 1; 0];
        else
            u_port = u_port / norm(u_port);
        end
        u_up = cross(b1, u_port);
        
        f_spec = [acc(1); acc(2); acc(3) + g];
        f_lat  = dot(f_spec, u_port);
        f_norm = max(dot(f_spec, u_up), 0.5);
        
        phi_raw(t)   = atan2(f_lat, f_norm);
        b1_seq(:, t) = b1;
        up_seq(:, t) = u_port;
        uu_seq(:, t) = u_up;
    end
    
    if tau_roll > 0
        alpha = dt / (tau_roll + dt);
        phi_fwd = zeros(1, N);
        phi_fwd(1) = phi_raw(1);
        for t = 2:N
            phi_fwd(t) = phi_fwd(t-1) + alpha * (phi_raw(t) - phi_fwd(t-1));
        end
        phi_seq = zeros(1, N);
        phi_seq(N) = phi_fwd(N);
        for t = N-1:-1:1
            phi_seq(t) = phi_seq(t+1) + alpha * (phi_fwd(t) - phi_seq(t+1));
        end
    else
        phi_seq = phi_raw;
    end
    
    T_seq = zeros(4, 4, N);
    for t = 1:N
        phi = phi_seq(t);
        b1  = b1_seq(:, t);
        b2  = cos(phi) * up_seq(:, t) - sin(phi) * uu_seq(:, t);
        b3  = sin(phi) * up_seq(:, t) + cos(phi) * uu_seq(:, t);
        
        T = eye(4);
        T(1:3, 1:3) = [b1, b2, b3];
        T(1:3, 4)   = pos_seq(:, t);
        T_seq(:, :, t) = T;
    end
end

function h_tf = create_fixedwing_model(ax, col, scale)
    h_tf = hgtransform('Parent', ax);
    s = scale;
    
    fuse_v = [
         0.34*s,  0.000*s, -0.005*s;
         0.13*s, -0.036*s,  0.022*s;
         0.13*s,  0.036*s,  0.022*s;
         0.13*s,  0.036*s, -0.022*s;
         0.13*s, -0.036*s, -0.022*s;
        -0.15*s, -0.028*s,  0.018*s;
        -0.15*s,  0.028*s,  0.018*s;
        -0.15*s,  0.028*s, -0.016*s;
        -0.15*s, -0.028*s, -0.016*s;
        -0.34*s,  0.000*s,  0.006*s
    ];
    fuse_f = [
        1 3 2 NaN; 1 4 3 NaN; 1 5 4 NaN; 1 2 5 NaN;
        2 3 7 6;   3 4 8 7;   4 5 9 8;   5 2 6 9;
        6 7 10 NaN; 7 8 10 NaN; 8 9 10 NaN; 9 6 10 NaN
    ];
    patch('Parent', h_tf, 'Vertices', fuse_v, 'Faces', fuse_f, ...
          'FaceColor', [0.22 0.25 0.30], 'EdgeColor', 'k', 'LineWidth', 0.55, 'HandleVisibility', 'off');
      
    canopy_v = [
        0.18*s,  0.000*s, 0.012*s;
        0.08*s, -0.024*s, 0.036*s;
        0.08*s,  0.024*s, 0.036*s;
       -0.03*s, -0.020*s, 0.028*s;
       -0.03*s,  0.020*s, 0.028*s
    ];
    canopy_f = [1 3 2 NaN; 2 3 5 4; 1 2 4 NaN; 1 5 3 NaN];
    patch('Parent', h_tf, 'Vertices', canopy_v, 'Faces', canopy_f, ...
          'FaceColor', [0.95 0.84 0.25], 'EdgeColor', 'k', 'LineWidth', 0.45, 'HandleVisibility', 'off');
      
    wing_span = 0.37 * s;
    dihedral  = 0.024 * s;
    winglet_h = 0.058 * s;
    for side = [-1, 1]
        y_tip = side * wing_span;
        wing_v = [
             0.08*s, side*0.026*s, 0.008*s;
            -0.09*s, side*0.024*s, 0.006*s;
            -0.16*s, y_tip,        dihedral;
            -0.06*s, y_tip,        dihedral
        ];
        patch('Parent', h_tf, 'Vertices', wing_v, 'Faces', [1 2 3 4], ...
              'FaceColor', col, 'FaceAlpha', 0.96, 'EdgeColor', 'k', 'LineWidth', 0.65, 'HandleVisibility', 'off');
          
        wlet_v = [
            -0.06*s, y_tip,              dihedral;
            -0.16*s, y_tip,              dihedral;
            -0.18*s, side*(wing_span+0.012*s), winglet_h;
            -0.11*s, side*(wing_span+0.012*s), winglet_h
        ];
        patch('Parent', h_tf, 'Vertices', wlet_v, 'Faces', [1 2 3 4], ...
              'FaceColor', col, 'FaceAlpha', 0.96, 'EdgeColor', 'k', 'LineWidth', 0.55, 'HandleVisibility', 'off');
    end
    
    htail_v = [
        -0.23*s, -0.135*s, 0.008*s; -0.31*s, -0.135*s, 0.008*s;
        -0.33*s,  0.000*s, 0.008*s; -0.31*s,  0.135*s, 0.008*s;
        -0.23*s,  0.135*s, 0.008*s; -0.21*s,  0.000*s, 0.008*s
    ];
    patch('Parent', h_tf, 'Vertices', htail_v, 'Faces', [1 2 3 4 5 6], ...
          'FaceColor', col, 'FaceAlpha', 0.92, 'EdgeColor', 'k', 'LineWidth', 0.55, 'HandleVisibility', 'off');
      
    vtail_v = [
        -0.20*s, 0.0, 0.008*s; -0.32*s, 0.0, 0.006*s;
        -0.34*s, 0.0, 0.098*s; -0.26*s, 0.0, 0.098*s
    ];
    patch('Parent', h_tf, 'Vertices', vtail_v, 'Faces', [1 2 3 4], ...
          'FaceColor', [0.22 0.25 0.30], 'EdgeColor', 'k', 'LineWidth', 0.55, 'HandleVisibility', 'off');
      
    theta = linspace(0, 2*pi, 24);
    r_prop = 0.068 * s;
    patch('Parent', h_tf, 'XData', 0.352*s * ones(size(theta)), ...
          'YData', r_prop * cos(theta), 'ZData', -0.005*s + r_prop * sin(theta), ...
          'FaceColor', [0.55 0.60 0.65], 'FaceAlpha', 0.30, ...
          'EdgeColor', [0.25 0.28 0.32], 'LineWidth', 0.8, 'HandleVisibility', 'off');
end

function draw_fixedwing_2d(ax, x, y, yaw, col, span)
    R2 = [cos(yaw), -sin(yaw); sin(yaw), cos(yaw)];
    wing_pts = R2 * [
         0.16*span, -0.14*span, -0.26*span, -0.10*span, -0.26*span, -0.14*span;
         0.00*span,  0.50*span,  0.50*span,  0.00*span, -0.50*span, -0.50*span
    ];
    patch(ax, x + wing_pts(1,:), y + wing_pts(2,:), col, ...
          'FaceAlpha', 0.92, 'EdgeColor', 'k', 'LineWidth', 0.75);
      
    tail_pts = R2 * [
        -0.32*span, -0.46*span, -0.49*span, -0.46*span, -0.32*span;
         0.00*span,  0.20*span,  0.00*span, -0.20*span,  0.00*span
    ];
    patch(ax, x + tail_pts(1,:), y + tail_pts(2,:), col, ...
          'FaceAlpha', 0.92, 'EdgeColor', 'k', 'LineWidth', 0.65);
      
    fuse_pts = R2 * [
         0.52*span,  0.18*span, -0.48*span,  0.18*span;
         0.00*span,  0.06*span,  0.00*span, -0.06*span
    ];
    patch(ax, x + fuse_pts(1,:), y + fuse_pts(2,:), [0.20 0.22 0.26], ...
          'EdgeColor', 'k', 'LineWidth', 0.65);
end

function style_journal_axes(ax)
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 9.5, ...
            'TickLabelInterpreter', 'latex', 'TickDir', 'out', ...
            'LineWidth', 0.85, 'Box', 'off', 'GridAlpha', 0.22);
end

function add_panel_label(ax, label_str)
    text(ax, 0.025, 0.93, ['\textbf{' label_str '}'], 'Units', 'normalized', ...
         'Interpreter', 'latex', 'FontSize', 10.5, 'VerticalAlignment', 'top');
    grid(ax, 'on');
end

function draw_urban_ground(ax, buildings, marge_obs)
    patch(ax, [-15 115 115 -15], [-15 -15 115 115], [0 0 0 0], ...
          [0.955 0.96 0.968], 'EdgeColor', [0.78 0.80 0.84], 'LineWidth', 0.8, 'HandleVisibility', 'off');
    for rc = [30.0, 70.0]
        plot3(ax, [rc rc], [-15 115], [0.08 0.08], '--', 'Color', [0.75 0.78 0.82], 'LineWidth', 0.85, 'HandleVisibility', 'off');
        plot3(ax, [-15 115], [rc rc], [0.08 0.08], '--', 'Color', [0.75 0.78 0.82], 'LineWidth', 0.85, 'HandleVisibility', 'off');
    end
    for b = 1:size(buildings, 1)
        bx = buildings(b, :);
        x0 = bx(1) - marge_obs; x1 = bx(2) + marge_obs;
        y0 = bx(3) - marge_obs; y1 = bx(4) + marge_obs;
        plot3(ax, [x0 x1 x1 x0 x0], [y0 y0 y1 y1 y0], 0.12*ones(1,5), '--', ...
              'Color', [0.75 0.35 0.30, 0.65], 'LineWidth', 0.75, 'HandleVisibility', 'off');
    end
end

function draw_skyscraper(ax, b, disp_name)
    h_total = b(6) - b(5);
    if h_total >= 75.0
        z_split = b(5) + 0.92 * h_total;
        draw_shaded_prism(ax, [b(1), b(2), b(3), b(4), b(5), z_split], disp_name, 13.0);
        
        dx = 0.16 * (b(2) - b(1));
        dy = 0.16 * (b(4) - b(3));
        draw_shaded_prism(ax, [b(1)+dx, b(2)-dx, b(3)+dy, b(4)-dy, z_split, b(6)], '', 0);
    else
        draw_shaded_prism(ax, b, disp_name, 13.0);
    end
end

function draw_shaded_prism(ax, b, disp_name, floor_step)
    verts = [
        b(1) b(3) b(5); b(2) b(3) b(5); b(2) b(4) b(5); b(1) b(4) b(5);
        b(1) b(3) b(6); b(2) b(3) b(6); b(2) b(4) b(6); b(1) b(4) b(6)
    ];
    faces = [1 2 6 5; 2 3 7 6; 3 4 8 7; 4 1 5 8; 5 6 7 8; 1 2 3 4];
    
    c_base = [0.73, 0.77, 0.82];
    c_top  = [0.91, 0.935, 0.965];
    v_cols = [repmat(c_base, 4, 1); repmat(c_top, 4, 1)];
    
    if isempty(disp_name)
        patch(ax, 'Vertices', verts, 'Faces', faces, 'FaceVertexCData', v_cols, ...
              'FaceColor', 'interp', 'FaceAlpha', 0.93, 'EdgeColor', [0.30 0.34 0.40], ...
              'LineWidth', 0.8, 'HandleVisibility', 'off');
    else
        patch(ax, 'Vertices', verts, 'Faces', faces, 'FaceVertexCData', v_cols, ...
              'FaceColor', 'interp', 'FaceAlpha', 0.93, 'EdgeColor', [0.30 0.34 0.40], ...
              'LineWidth', 0.8, 'DisplayName', disp_name);
    end
    
    if floor_step > 0
        z_levels = (b(5) + floor_step):floor_step:(b(6) - 3.5);
        if ~isempty(z_levels)
            px = []; py = []; pz = [];
            for zf = z_levels
                px = [px, b(1), b(2), b(2), b(1), b(1), nan]; %#ok<AGROW>
                py = [py, b(3), b(3), b(4), b(4), b(3), nan]; %#ok<AGROW>
                pz = [pz, zf,   zf,   zf,   zf,   zf,   nan]; %#ok<AGROW>
            end
            plot3(ax, px, py, pz, '-', 'Color', [0.48 0.53 0.60, 0.45], ...
                  'LineWidth', 0.5, 'HandleVisibility', 'off');
        end
    end
end
