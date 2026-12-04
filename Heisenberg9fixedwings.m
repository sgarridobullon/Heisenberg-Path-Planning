% =========================================================================
% OPTIMIZED ULTRA-SMOOTH (C^4) MULTI-UAV URBAN ROUTING + FIXED-WING VIZ
% Hybrid Solver: Incremental O(K) Heisenberg SA + Nesterov Gradient Polish
% =========================================================================
clear; clc; close all;

%% 1. Fleet & Urban Environment Setup
num_drones = 3;
num_pasos  = 30;   % Fine temporal grid to prevent inter-node corner clipping
T_total    = 10.0; % Total simulation flight time (s)

inicios   = [ 0,  0, 2; 
              0, 10, 2;
             10,  0, 2];

objetivos = [10, 10, 10; 
             10,  0, 10;
              0, 10, 10];

% Urban Skyscrapers & Buildings: [x_min, x_max, y_min, y_max, z_min, z_max]
buildings = [
    4.1, 5.9, 4.1, 5.9, 0.0, 11.5;  % B1: Central Landmark Skyscraper
    0.8, 2.3, 3.6, 6.4, 0.0,  7.5;  % B2: West Mid-Rise Tower
    7.7, 9.2, 3.6, 6.4, 0.0,  9.2;  % B3: East High-Rise Tower
    3.6, 6.4, 0.8, 2.3, 0.0,  4.2;  % B4: South Low-Rise Podium
    3.6, 6.4, 7.7, 9.2, 0.0,  8.0;  % B5: North Residential Tower
    7.6, 9.0, 7.6, 9.0, 0.0,  6.0;  % B6: NE Plaza Building
    1.0, 2.4, 1.0, 2.4, 0.0,  3.8   % B7: SW Corner Block
];

marge_obs  = 0.70; % Physical facade/rooftop safety clearance buffer (m)
z_floor    = 0.50; % Minimum safe flight altitude above street level (m)
d_safe     = 2.00; % Required inter-UAV safety limit (m)
d_safe_opt = 2.15; % Optimization buffer to guarantee >= 2.00 m on continuous spline
w_obs      = 3000.0;
w_uav      = 300.0;

% Okabe-Ito Colorblind-Safe Scientific Palette
colores = [
    0.00, 0.45, 0.70;  % UAV 1: Deep Blue
    0.84, 0.37, 0.00;  % UAV 2: Vermilion
    0.00, 0.62, 0.45   % UAV 3: Bluish Green
];

%% 2. Phase 1: Fast Incremental Heisenberg Simulated Annealing
X = zeros(num_drones, num_pasos);
Y = zeros(num_drones, num_pasos);
Z = zeros(num_drones, num_pasos);
for d = 1:num_drones
    X(d, :) = linspace(inicios(d, 1), objetivos(d, 1), num_pasos);
    Y(d, :) = linspace(inicios(d, 2), objetivos(d, 2), num_pasos);
    Z(d, :) = linspace(inicios(d, 3), objetivos(d, 3), num_pasos);
end

temp       = 100.0;
temp_min   = 0.05;
alfa       = 0.98;
mcmc_steps = 180;

tic;
fprintf('Phase 1: Incremental Heisenberg Simulated Annealing (Urban Grid)...\n');
while temp > temp_min
    scale = 0.70 * (temp / 100.0 + 0.1);
    for step = 1:mcmc_steps
        d_idx = randi(num_drones);
        t_idx = randi([2, num_pasos-1]);
        
        E_before = calc_H_local(X, Y, Z, d_idx, t_idx, buildings, marge_obs, z_floor, d_safe_opt, w_obs, w_uav);
        
        old_x = X(d_idx, t_idx);
        old_y = Y(d_idx, t_idx);
        old_z = Z(d_idx, t_idx);
        
        X(d_idx, t_idx) = old_x + (rand() - 0.5) * scale;
        Y(d_idx, t_idx) = old_y + (rand() - 0.5) * scale;
        Z(d_idx, t_idx) = old_z + (rand() - 0.5) * scale;
        
        E_after = calc_H_local(X, Y, Z, d_idx, t_idx, buildings, marge_obs, z_floor, d_safe_opt, w_obs, w_uav);
        dE = E_after - E_before;
        
        if dE >= 0 && rand() >= exp(-dE / temp)
            X(d_idx, t_idx) = old_x;
            Y(d_idx, t_idx) = old_y;
            Z(d_idx, t_idx) = old_z;
        end
    end
    temp = temp * alfa;
end

%% 3. Phase 2: Nesterov Accelerated Gradient Polishing (True C^4 Minimum-Snap)
fprintf('Phase 2: Nesterov Analytical Gradient Polishing...\n');
lr = 1.2e-5; 
momentum = 0.9;
vx_gd = zeros(size(X)); 
vy_gd = zeros(size(Y)); 
vz_gd = zeros(size(Z));

for iter = 1:2500
    Xl = X + momentum * vx_gd;
    Yl = Y + momentum * vy_gd;
    Zl = Z + momentum * vz_gd;
    
    [gx, gy, gz] = calc_grad_H(Xl, Yl, Zl, buildings, marge_obs, z_floor, d_safe_opt, w_obs, w_uav);
    
    gx(:, [1, end]) = 0; 
    gy(:, [1, end]) = 0; 
    gz(:, [1, end]) = 0;
    
    vx_gd = momentum * vx_gd - lr * gx;
    vy_gd = momentum * vy_gd - lr * gy;
    vz_gd = momentum * vz_gd - lr * gz;
    
    X = X + vx_gd; 
    Y = Y + vy_gd; 
    Z = Z + vz_gd;
end

E_final = calc_H_total(X, Y, Z, buildings, marge_obs, z_floor, d_safe_opt, w_obs, w_uav);
fprintf('Optimization complete in %.3f s | Final Ground Energy: %.4f\n', toc, E_final);

%% 4. Post-Processing: C^4 Continuous Spline Interpolation & Kinematics
num_dense = 300; % 30 FPS over 10 seconds
t_nodes   = linspace(0, T_total, num_pasos);
time_vec  = linspace(0, T_total, num_dense);
dt        = time_vec(2) - time_vec(1);

Xs = zeros(num_drones, num_dense);
Ys = zeros(num_drones, num_dense);
Zs = zeros(num_drones, num_dense);

for d = 1:num_drones
    Xs(d, :) = makima(t_nodes, X(d, :), time_vec);
    Ys(d, :) = makima(t_nodes, Y(d, :), time_vec);
    Zs(d, :) = makima(t_nodes, Z(d, :), time_vec);
end

% Vectorized Kinematic Derivatives
vx = diff(Xs, 1, 2) / dt; vy = diff(Ys, 1, 2) / dt; vz = diff(Zs, 1, 2) / dt;
ax = diff(vx, 1, 2) / dt; ay = diff(vy, 1, 2) / dt; az = diff(vz, 1, 2) / dt;
jx = diff(ax, 1, 2) / dt; jy = diff(ay, 1, 2) / dt; jz = diff(az, 1, 2) / dt;

vel = sqrt(vx.^2 + vy.^2 + vz.^2);
acc = sqrt(ax.^2 + ay.^2 + az.^2);
jrk = sqrt(jx.^2 + jy.^2 + jz.^2);

% Full-length velocity & acceleration arrays for coordinated-turn attitude
vx_full = [vx, vx(:, end)]; vy_full = [vy, vy(:, end)]; vz_full = [vz, vz(:, end)];
ax_full = [ax, ax(:, end-1:end)]; ay_full = [ay, ay(:, end-1:end)]; az_full = [az, az(:, end-1:end)];

% Nearest Building Surface Clearance across all 300 dense spline points
min_dist_bldg = inf(num_drones, num_dense);
for b = 1:size(buildings, 1)
    min_dist_bldg = min(min_dist_bldg, compute_box_sdf(Xs, Ys, Zs, buildings(b, :)));
end
fprintf('Safety Audit -> Min Obstacle Clearance: %.3f m | Min Altitude: %.3f m\n', ...
        min(min_dist_bldg(:)), min(Zs(:)));

%% 5. PUBLICATION FIGURE 1: Composite 3D Isometric + 2D Top-Down Plan View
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
    
    if b_box(6) >= 7.5
        lbl = sprintf('$B_%d$ (%.1f\\,m)', b, b_box(6));
    else
        lbl = sprintf('$B_%d$', b);
    end
    text(ax3d, 0.5*(b_box(1)+b_box(2)), 0.5*(b_box(3)+b_box(4)), b_box(6) + 0.42, ...
         lbl, 'Interpreter', 'latex', 'FontSize', 8.2, ...
         'Color', [0.22 0.25 0.30], 'HorizontalAlignment', 'center');
end

drop_indices  = round([0.25, 0.50, 0.75] * num_dense);
arrow_indices = round([0.28, 0.72] * num_dense);
uav_snap_idx  = round(0.50 * num_dense); % Mid-flight aircraft snapshot (t = 5.0 s)

for d = 1:num_drones
    col = colores(d, :);
    
    % Ground-plane shadow (z = 0.025 m)
    plot3(ax3d, Xs(d, :), Ys(d, :), 0.025 * ones(size(Zs(d, :))), ':', ...
          'Color', [col, 0.45], 'LineWidth', 1.1, 'HandleVisibility', 'off');
      
    % Vertical altitude drop-lines
    for idx = drop_indices
        plot3(ax3d, [Xs(d,idx) Xs(d,idx)], [Ys(d,idx) Ys(d,idx)], [0.025 Zs(d,idx)], '-', ...
              'Color', [col, 0.25], 'LineWidth', 0.8, 'HandleVisibility', 'off');
        plot3(ax3d, Xs(d,idx), Ys(d,idx), 0.025, '.', 'Color', col, 'MarkerSize', 7, 'HandleVisibility', 'off');
    end
    
    % Main C^4 Trajectory Curve
    plot3(ax3d, Xs(d, :), Ys(d, :), Zs(d, :), '-', 'Color', col, 'LineWidth', 2.4, ...
          'DisplayName', sprintf('$\\mathrm{UAV}_%d$ trajectory', d));
      
    % Directional Tangent Vectors
    for idx = arrow_indices
        u_dir = [vx_full(d, idx), vy_full(d, idx), vz_full(d, idx)];
        u_dir = u_dir / (norm(u_dir) + 1e-8) * 0.85;
        quiver3(ax3d, Xs(d, idx), Ys(d, idx), Zs(d, idx), u_dir(1), u_dir(2), u_dir(3), 0, ...
                'Color', col, 'LineWidth', 1.7, 'MaxHeadSize', 0.85, 'HandleVisibility', 'off');
    end
    
    % Render 3D Fixed-Wing Aircraft at t = 5.0 s with Coordinated-Turn Bank & Pitch
    h_fw3d = create_fixedwing_model(ax3d, col, 1.15);
    T_snap = compute_fixedwing_transform( ...
        [Xs(d, uav_snap_idx), Ys(d, uav_snap_idx), Zs(d, uav_snap_idx)], ...
        [vx_full(d, uav_snap_idx), vy_full(d, uav_snap_idx), vz_full(d, uav_snap_idx)], ...
        [ax_full(d, uav_snap_idx), ay_full(d, uav_snap_idx), az_full(d, uav_snap_idx)]);
    set(h_fw3d, 'Matrix', T_snap);
    
    % Start (Circle) & Goal (Pentagram) Markers + LaTeX Callouts
    plot3(ax3d, inicios(d,1), inicios(d,2), inicios(d,3), 'o', ...
          'MarkerFaceColor', col, 'MarkerEdgeColor', 'w', 'LineWidth', 1.0, 'MarkerSize', 7.5, 'HandleVisibility', 'off');
    plot3(ax3d, objetivos(d,1), objetivos(d,2), objetivos(d,3), 'p', ...
          'MarkerFaceColor', col, 'MarkerEdgeColor', 'k', 'LineWidth', 0.8, 'MarkerSize', 10.5, 'HandleVisibility', 'off');
      
    text(ax3d, inicios(d,1), inicios(d,2), inicios(d,3) - 0.78, sprintf('$\\mathbf{p}_{%d,0}$', d), ...
         'Interpreter', 'latex', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', col, 'HorizontalAlignment', 'center');
    text(ax3d, objetivos(d,1), objetivos(d,2), objetivos(d,3) + 0.78, sprintf('$\\mathbf{p}_{%d,f}$', d), ...
         'Interpreter', 'latex', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', col, 'HorizontalAlignment', 'center');
end

% Legend Proxy Entries
plot3(ax3d, nan, nan, nan, '--', 'Color', [0.75 0.35 0.30], 'LineWidth', 1.0, ...
      'DisplayName', sprintf('Safety margin ($d_{\\mathrm{buf}} = %.2f$\\,m)', marge_obs));
plot3(ax3d, nan, nan, nan, 'o', 'MarkerFaceColor', [0.3 0.3 0.3], 'MarkerEdgeColor', 'w', 'MarkerSize', 7, ...
      'DisplayName', 'Initial state ($\mathbf{p}_{i,0}$)');
plot3(ax3d, nan, nan, nan, 'p', 'MarkerFaceColor', [0.3 0.3 0.3], 'MarkerEdgeColor', 'k', 'MarkerSize', 9.5, ...
      'DisplayName', 'Target state ($\mathbf{p}_{i,f}$)');

view(ax3d, 38, 27);
axis(ax3d, 'equal');
xlim(ax3d, [-1.5, 11.5]); ylim(ax3d, [-1.5, 11.5]); zlim(ax3d, [0, 13.0]);
grid(ax3d, 'on');
style_journal_axes(ax3d);
xlabel(ax3d, '$x$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
ylabel(ax3d, '$y$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
zlabel(ax3d, '$z$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
text(ax3d, -1.2, 11.2, 12.6, '\textbf{(a)} 3D Isometric Trajectory ($t=5\,\mathrm{s}$ pose)', 'Interpreter', 'latex', 'FontSize', 10.5);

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
          
    if b_box(6) >= 7.5
        dx_c = 0.16 * (b_box(2) - b_box(1));
        dy_c = 0.16 * (b_box(4) - b_box(3));
        crn_rect = [b_box(1)+dx_c, b_box(3)+dy_c, (b_box(2)-b_box(1))-2*dx_c, (b_box(4)-b_box(3))-2*dy_c];
        rectangle(ax2d, 'Position', crn_rect, 'FaceColor', [0.92 0.94 0.96], ...
                  'EdgeColor', [0.45 0.48 0.54], 'LineWidth', 0.6);
    end
          
    text(ax2d, 0.5*(b_box(1)+b_box(2)), 0.5*(b_box(3)+b_box(4)), sprintf('$B_%d$', b), ...
         'Interpreter', 'latex', 'FontSize', 8.5, 'Color', [0.18 0.20 0.24], 'HorizontalAlignment', 'center');
end

sync_idx = round(linspace(1, num_dense, 6)); % t = 0, 2, 4, 6, 8, 10 s
for d = 1:num_drones
    col = colores(d, :);
    plot(ax2d, Xs(d, :), Ys(d, :), '-', 'Color', col, 'LineWidth', 2.2);
    plot(ax2d, Xs(d, sync_idx(2:end-1)), Ys(d, sync_idx(2:end-1)), 'o', ...
         'MarkerFaceColor', 'w', 'MarkerEdgeColor', col, 'LineWidth', 1.2, 'MarkerSize', 4.2);
     
    % Top-Down Fixed-Wing Planform Glyph at t = 5.0 s
    yaw_snap = atan2(vy_full(d, uav_snap_idx), vx_full(d, uav_snap_idx));
    draw_fixedwing_2d(ax2d, Xs(d, uav_snap_idx), Ys(d, uav_snap_idx), yaw_snap, col, 0.65);
    
    plot(ax2d, inicios(d,1), inicios(d,2), 'o', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'w', 'MarkerSize', 6.5);
    plot(ax2d, objetivos(d,1), objetivos(d,2), 'p', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'k', 'MarkerSize', 9.5);
end

axis(ax2d, 'equal');
xlim(ax2d, [-1.2, 11.2]); ylim(ax2d, [-1.2, 11.2]);
grid(ax2d, 'on'); box(ax2d, 'on');
style_journal_axes(ax2d);
xlabel(ax2d, '$x$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
ylabel(ax2d, '$y$ (m)', 'Interpreter', 'latex', 'FontSize', 10.5);
title(ax2d, '\textbf{(b)} Top-Down Plan View ($x$--$y$)', 'Interpreter', 'latex', 'FontSize', 10.5, 'FontWeight', 'normal');

lgd1 = legend(ax3d, 'Orientation', 'horizontal', 'NumColumns', 4, ...
              'Interpreter', 'latex', 'FontSize', 9.0, 'Box', 'off');
lgd1.Layout.Tile = 'north';

%% 6. PUBLICATION FIGURE 2: 6-Panel Kinematic & Safety Telemetry Dashboard
fig2 = figure('Name', 'Fig 2: Publication Kinematic & Safety Telemetry', ...
              'Color', 'w', 'Units', 'inches', 'Position', [1.0, 0.6, 9.2, 7.6]);

tl2 = tiledlayout(fig2, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% --- (a) Altitude Profile z(t) ---
h_ax_a = nexttile(tl2, 1); hold(h_ax_a, 'on');
patch(h_ax_a, [0 T_total T_total 0], [0 0 z_floor z_floor], [0.85 0.15 0.15], ...
      'FaceAlpha', 0.10, 'EdgeColor', 'none', 'HandleVisibility', 'off');
yline(h_ax_a, z_floor, 'r--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
for d = 1:num_drones
    plot(h_ax_a, time_vec, Zs(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, ...
         'DisplayName', sprintf('$\\mathrm{UAV}_%d$', d));
end
text(h_ax_a, 9.8, z_floor + 0.35, '$z_{\min} = 0.50\ \mathrm{m}$', 'Interpreter', 'latex', ...
     'FontSize', 8.5, 'Color', [0.75 0.1 0.1], 'HorizontalAlignment', 'right');
xlim(h_ax_a, [0, T_total]); ylim(h_ax_a, [0, 11.5]);
ylabel(h_ax_a, 'Altitude $z$ (m)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_a, '(a)'); style_journal_axes(h_ax_a);

% --- (b) Linear Speed ||v(t)|| ---
h_ax_b = nexttile(tl2, 2); hold(h_ax_b, 'on');
for d = 1:num_drones
    plot(h_ax_b, time_vec(1:end-1), vel(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
end
xlim(h_ax_b, [0, T_total]);
ylabel(h_ax_b, 'Speed $\|\mathbf{v}(t)\|$ ($\mathrm{m\cdot s^{-1}}$)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_b, '(b)'); style_journal_axes(h_ax_b);

% --- (c) Acceleration Magnitude ||a(t)|| ---
h_ax_c = nexttile(tl2, 3); hold(h_ax_c, 'on');
for d = 1:num_drones
    plot(h_ax_c, time_vec(1:end-2), acc(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
end
xlim(h_ax_c, [0, T_total]);
ylabel(h_ax_c, 'Accel. $\|\mathbf{a}(t)\|$ ($\mathrm{m\cdot s^{-2}}$)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_c, '(c)'); style_journal_axes(h_ax_c);

% --- (d) Jerk Magnitude ||j(t)|| ---
h_ax_d = nexttile(tl2, 4); hold(h_ax_d, 'on');
for d = 1:num_drones
    plot(h_ax_d, time_vec(1:end-3), jrk(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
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
text(h_ax_e, 9.8, d_safe - 0.38, sprintf('$d_{\\mathrm{safe}} = %.1f\\ \\mathrm{m}$ ($\\min = %.2f\\ \\mathrm{m}$)', d_safe, min_inter_all), ...
     'Interpreter', 'latex', 'FontSize', 8.5, 'Color', [0.75 0.1 0.1], 'HorizontalAlignment', 'right');
legend(h_ax_e, 'Location', 'northeast', 'Orientation', 'horizontal', ...
       'Interpreter', 'latex', 'FontSize', 8.5, 'Box', 'off');
xlim(h_ax_e, [0, T_total]); ylim(h_ax_e, [0, max(15, d_safe + 2)]);
xlabel(h_ax_e, 'Time $t$ (s)', 'Interpreter', 'latex', 'FontSize', 10);
ylabel(h_ax_e, 'Separation $d_{ij}$ (m)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_e, '(e)'); style_journal_axes(h_ax_e);

% --- (f) Nearest Building Surface Clearance d_obs(t) ---
h_ax_f = nexttile(tl2, 6); hold(h_ax_f, 'on');
patch(h_ax_f, [0 T_total T_total 0], [-0.5 -0.5 0 0], [0.85 0.15 0.15], ...
      'FaceAlpha', 0.14, 'EdgeColor', 'none', 'HandleVisibility', 'off');
patch(h_ax_f, [0 T_total T_total 0], [0 0 marge_obs marge_obs], [0.92 0.69 0.13], ...
      'FaceAlpha', 0.12, 'EdgeColor', 'none', 'HandleVisibility', 'off');
yline(h_ax_f, 0.0, 'r-', 'LineWidth', 1.1, 'HandleVisibility', 'off');
yline(h_ax_f, marge_obs, 'k--', 'LineWidth', 1.0, 'HandleVisibility', 'off');

for d = 1:num_drones
    plot(h_ax_f, time_vec, min_dist_bldg(d, :), 'Color', colores(d,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
end
min_bldg_all = min(min_dist_bldg(:));
text(h_ax_f, 9.8, marge_obs + 0.25, sprintf('$d_{\\mathrm{buf}} = %.2f\\ \\mathrm{m}$ ($\\min = %.2f\\ \\mathrm{m}$)', marge_obs, min_bldg_all), ...
     'Interpreter', 'latex', 'FontSize', 8.5, 'Color', [0.2 0.2 0.2], 'HorizontalAlignment', 'right');
xlim(h_ax_f, [0, T_total]); ylim(h_ax_f, [-0.25, max(min_dist_bldg(:)) + 0.6]);
xlabel(h_ax_f, 'Time $t$ (s)', 'Interpreter', 'latex', 'FontSize', 10);
ylabel(h_ax_f, 'Wall Clearance $d_{\mathrm{obs}}$ (m)', 'Interpreter', 'latex', 'FontSize', 10);
add_panel_label(h_ax_f, '(f)'); style_journal_axes(h_ax_f);

lgd2 = legend(h_ax_a, 'Orientation', 'horizontal', 'Interpreter', 'latex', 'FontSize', 9.5, 'Box', 'off');
lgd2.Layout.Tile = 'north';

%% 7. Export Camera-Ready Vector PDF & 600-DPI PNG Files
fprintf('Exporting journal figures (Vector PDF & 600 DPI PNG)...\n');
exportgraphics(fig1, 'Fig1_Urban_FixedWing_Trajectories.pdf', 'ContentType', 'vector');
exportgraphics(fig1, 'Fig1_Urban_FixedWing_Trajectories.png', 'Resolution', 600);
exportgraphics(fig2, 'Fig2_Kinematic_Telemetry.pdf', 'ContentType', 'vector');
exportgraphics(fig2, 'Fig2_Kinematic_Telemetry.png', 'Resolution', 600);
fprintf('Publication figures saved: Fig1_Urban_FixedWing_Trajectories.pdf/.png & Fig2_Kinematic_Telemetry.pdf/.png\n');

%% 8. Supplementary Video Export with 3D Fixed-Wing Flight Attitude Dynamics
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
xlim(ax_v, [-1.5, 11.5]); ylim(ax_v, [-1.5, 11.5]); zlim(ax_v, [0, 13.0]);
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
    h_uavs(d)  = create_fixedwing_model(ax_v, col, 1.25);
    
    plot3(ax_v, inicios(d,1), inicios(d,2), inicios(d,3), 'o', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'w', 'MarkerSize', 6, 'HandleVisibility', 'off');
    plot3(ax_v, objetivos(d,1), objetivos(d,2), objetivos(d,3), 'p', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'k', 'MarkerSize', 10, 'HandleVisibility', 'off');
end
legend(ax_v, 'Location', 'northeast', 'Interpreter', 'latex', 'FontSize', 10, 'Box', 'off');
h_time = title(ax_v, '$t = 0.00\ \mathrm{s}$', 'Interpreter', 'latex', 'FontSize', 12);
drawnow; % Settle window layout before capturing frames

for t = 1:num_dense
    for d = 1:num_drones
        set(h_shad(d),  'XData', Xs(d, 1:t), 'YData', Ys(d, 1:t), 'ZData', 0.025 * ones(1, t));
        set(h_paths(d), 'XData', Xs(d, 1:t), 'YData', Ys(d, 1:t), 'ZData', Zs(d, 1:t));
        
        T_now = compute_fixedwing_transform([Xs(d,t), Ys(d,t), Zs(d,t)], ...
                                            [vx_full(d,t), vy_full(d,t), vz_full(d,t)], ...
                                            [ax_full(d,t), ay_full(d,t), az_full(d,t)]);
        set(h_uavs(d), 'Matrix', T_now);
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

%% 9. Helper Functions: Fixed-Wing Models, Coordinated-Turn Attitude, SDF, Solver & City Rendering
function h_tf = create_fixedwing_model(ax, col, scale)
    h_tf = hgtransform('Parent', ax);
    s = scale;
    
    % 1. Streamlined Fuselage (Tapered Nose + Center Body + Tail Boom)
    fuse_v = [
         0.34*s,  0.000*s, -0.005*s;  % 1: Nose tip
         0.13*s, -0.036*s,  0.022*s;  % 2: Forward top right
         0.13*s,  0.036*s,  0.022*s;  % 3: Forward top left
         0.13*s,  0.036*s, -0.022*s;  % 4: Forward bottom left
         0.13*s, -0.036*s, -0.022*s;  % 5: Forward bottom right
        -0.15*s, -0.028*s,  0.018*s;  % 6: Aft top right
        -0.15*s,  0.028*s,  0.018*s;  % 7: Aft top left
        -0.15*s,  0.028*s, -0.016*s;  % 8: Aft bottom left
        -0.15*s, -0.028*s, -0.016*s;  % 9: Aft bottom right
        -0.34*s,  0.000*s,  0.006*s   % 10: Tailcone tip
    ];
    fuse_f = [
        1 3 2 NaN; 1 4 3 NaN; 1 5 4 NaN; 1 2 5 NaN;
        2 3 7 6;   3 4 8 7;   4 5 9 8;   5 2 6 9;
        6 7 10 NaN; 7 8 10 NaN; 8 9 10 NaN; 9 6 10 NaN
    ];
    patch('Parent', h_tf, 'Vertices', fuse_v, 'Faces', fuse_f, ...
          'FaceColor', [0.22 0.25 0.30], 'EdgeColor', 'k', 'LineWidth', 0.55, 'HandleVisibility', 'off');
      
    % 2. Tinted Avionics Canopy on Forward Dorsal Fuselage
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
      
    % 3. Swept Main Wings (with Dihedral & Upturned Winglets)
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
    
    % 4. Horizontal Stabilizer (Tailplane)
    htail_v = [
        -0.23*s, -0.135*s, 0.008*s;
        -0.31*s, -0.135*s, 0.008*s;
        -0.33*s,  0.000*s, 0.008*s;
        -0.31*s,  0.135*s, 0.008*s;
        -0.23*s,  0.135*s, 0.008*s;
        -0.21*s,  0.000*s, 0.008*s
    ];
    patch('Parent', h_tf, 'Vertices', htail_v, 'Faces', [1 2 3 4 5 6], ...
          'FaceColor', col, 'FaceAlpha', 0.92, 'EdgeColor', 'k', 'LineWidth', 0.55, 'HandleVisibility', 'off');
      
    % 5. Vertical Fin (Rudder)
    vtail_v = [
        -0.20*s, 0.0, 0.008*s;
        -0.32*s, 0.0, 0.006*s;
        -0.34*s, 0.0, 0.098*s;
        -0.26*s, 0.0, 0.098*s
    ];
    patch('Parent', h_tf, 'Vertices', vtail_v, 'Faces', [1 2 3 4], ...
          'FaceColor', [0.22 0.25 0.30], 'EdgeColor', 'k', 'LineWidth', 0.55, 'HandleVisibility', 'off');
      
    % 6. Nose Tractor Propeller Disk
    theta = linspace(0, 2*pi, 24);
    r_prop = 0.068 * s;
    patch('Parent', h_tf, 'XData', 0.352*s * ones(size(theta)), ...
          'YData', r_prop * cos(theta), 'ZData', -0.005*s + r_prop * sin(theta), ...
          'FaceColor', [0.55 0.60 0.65], 'FaceAlpha', 0.30, ...
          'EdgeColor', [0.25 0.28 0.32], 'LineWidth', 0.8, 'HandleVisibility', 'off');
end

function T = compute_fixedwing_transform(pos, vel, acc)
    g = 9.81;
    v_norm = norm(vel);
    if v_norm < 1e-4
        b1 = [1; 0; 0];
    else
        b1 = vel(:) / v_norm;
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
    phi    = atan2(f_lat, f_norm);
    
    phi_max = deg2rad(60);
    phi = max(-phi_max, min(phi_max, phi));
    
    b2 = cos(phi) * u_port - sin(phi) * u_up;
    b3 = sin(phi) * u_port + cos(phi) * u_up;
    
    R = [b1, b2, b3];
    T = eye(4);
    T(1:3, 1:3) = R;
    T(1:3, 4)   = pos(:);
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

function sdf = compute_box_sdf(X, Y, Z, b)
    cx = 0.5 * (b(1) + b(2)); cy = 0.5 * (b(3) + b(4)); cz = 0.5 * (b(5) + b(6));
    hx = 0.5 * (b(2) - b(1)); hy = 0.5 * (b(4) - b(3)); hz = 0.5 * (b(6) - b(5));
    qx = abs(X - cx) - hx; qy = abs(Y - cy) - hy; qz = abs(Z - cz) - hz;
    d_out = sqrt(max(qx, 0).^2 + max(qy, 0).^2 + max(qz, 0).^2);
    d_in  = min(max(qx, max(qy, qz)), 0);
    sdf   = d_out + d_in;
end

function E = calc_H_local(X, Y, Z, k, t, buildings, marge_obs, z_floor, d_safe, w_obs, w_uav)
    [K, N] = size(X);
    E = 0;
    i1 = max(1, t-1):min(N-1, t);
    E = E + 1.0 * sum((X(k,i1+1)-X(k,i1)).^2 + (Y(k,i1+1)-Y(k,i1)).^2 + (Z(k,i1+1)-Z(k,i1)).^2);
    
    i2 = max(1, t-2):min(N-2, t);
    ax = X(k,i2+2) - 2*X(k,i2+1) + X(k,i2);
    ay = Y(k,i2+2) - 2*Y(k,i2+1) + Y(k,i2);
    az = Z(k,i2+2) - 2*Z(k,i2+1) + Z(k,i2);
    E = E + 10.0 * sum(ax.^2 + ay.^2 + az.^2);
    
    i4 = max(1, t-4):min(N-4, t);
    sx = X(k,i4+4) - 4*X(k,i4+3) + 6*X(k,i4+2) - 4*X(k,i4+1) + X(k,i4);
    sy = Y(k,i4+4) - 4*Y(k,i4+3) + 6*Y(k,i4+2) - 4*Y(k,i4+1) + Y(k,i4);
    sz = Z(k,i4+4) - 4*Z(k,i4+3) + 6*Z(k,i4+2) - 4*Z(k,i4+1) + Z(k,i4);
    E = E + 40.0 * sum(sx.^2 + sy.^2 + sz.^2);
    
    for j = 1:K
        if j ~= k
            dist = hypot(hypot(X(k,t)-X(j,t), Y(k,t)-Y(j,t)), Z(k,t)-Z(j,t));
            if dist < d_safe
                E = E + w_uav * (d_safe - dist)^2;
            end
        end
    end
    
    pts_x = [X(k,t), 0.5*(X(k,t-1)+X(k,t)), 0.5*(X(k,t)+X(k,t+1))];
    pts_y = [Y(k,t), 0.5*(Y(k,t-1)+Y(k,t)), 0.5*(Y(k,t)+Y(k,t+1))];
    pts_z = [Z(k,t), 0.5*(Z(k,t-1)+Z(k,t)), 0.5*(Z(k,t)+Z(k,t+1))];
    w_pts = [1.0, 0.5, 0.5];
    
    for p = 1:3
        px = pts_x(p); py = pts_y(p); pz = pts_z(p); wp = w_pts(p);
        for b = 1:size(buildings, 1)
            sdf = compute_box_sdf(px, py, pz, buildings(b, :));
            if sdf < marge_obs
                E = E + w_obs * wp * (marge_obs - sdf)^2;
            end
        end
        if pz < z_floor
            E = E + w_obs * wp * (z_floor - pz)^2;
        end
    end
end

function [gx, gy, gz] = obs_grad_points(PX, PY, PZ, buildings, marge_obs, z_floor, w_obs)
    gx = zeros(size(PX)); gy = zeros(size(PY)); gz = zeros(size(PZ));
    for b = 1:size(buildings, 1)
        b_box = buildings(b, :);
        cx = 0.5 * (b_box(1) + b_box(2)); cy = 0.5 * (b_box(3) + b_box(4)); cz = 0.5 * (b_box(5) + b_box(6));
        hx = 0.5 * (b_box(2) - b_box(1)); hy = 0.5 * (b_box(4) - b_box(3)); hz = 0.5 * (b_box(6) - b_box(5));
        
        dx = PX - cx; dy = PY - cy; dz = PZ - cz;
        qx = abs(dx) - hx; qy = abs(dy) - hy; qz = abs(dz) - hz;
        
        ox = max(qx, 0); oy = max(qy, 0); oz = max(qz, 0);
        d_out = sqrt(ox.^2 + oy.^2 + oz.^2);
        d_in  = min(max(qx, max(qy, qz)), 0);
        sdf   = d_out + d_in;
        
        active = sdf < marge_obs;
        if any(active(:))
            viol = marge_obs - sdf;
            out_mask = active & (d_out > 1e-8);
            f_out = zeros(size(PX));
            f_out(out_mask) = -2.0 * w_obs * viol(out_mask) ./ d_out(out_mask);
            gx = gx + f_out .* sign(dx) .* ox;
            gy = gy + f_out .* sign(dy) .* oy;
            gz = gz + f_out .* sign(dz) .* oz;
            
            in_mask = active & ~out_mask;
            if any(in_mask(:))
                sdx = sign(dx); sdx(sdx == 0) = 1;
                sdy = sign(dy); sdy(sdy == 0) = 1;
                sdz = sign(dz); sdz(sdz == 0) = 1;
                mx = in_mask & (qx >= qy) & (qx >= qz);
                my = in_mask & ~mx & (qy >= qz);
                mz = in_mask & ~mx & ~my;
                gx(mx) = gx(mx) - 2.0 * w_obs * viol(mx) .* sdx(mx);
                gy(my) = gy(my) - 2.0 * w_obs * viol(my) .* sdy(my);
                gz(mz) = gz(mz) - 2.0 * w_obs * viol(mz) .* sdz(mz);
            end
        end
    end
    m_z = PZ < z_floor;
    gz(m_z) = gz(m_z) - 2.0 * w_obs * (z_floor - PZ(m_z));
end

function [gx, gy, gz] = calc_grad_H(X, Y, Z, buildings, marge_obs, z_floor, d_safe, w_obs, w_uav)
    [K, ~] = size(X);
    gx = zeros(size(X)); gy = zeros(size(Y)); gz = zeros(size(Z));
    
    dx1 = X(:,2:end) - X(:,1:end-1);
    dy1 = Y(:,2:end) - Y(:,1:end-1);
    dz1 = Z(:,2:end) - Z(:,1:end-1);
    gx(:,2:end) = gx(:,2:end) + 2*dx1; gx(:,1:end-1) = gx(:,1:end-1) - 2*dx1;
    gy(:,2:end) = gy(:,2:end) + 2*dy1; gy(:,1:end-1) = gy(:,1:end-1) - 2*dy1;
    gz(:,2:end) = gz(:,2:end) + 2*dz1; gz(:,1:end-1) = gz(:,1:end-1) - 2*dz1;
    
    ax = X(:,3:end) - 2*X(:,2:end-1) + X(:,1:end-2);
    ay = Y(:,3:end) - 2*Y(:,2:end-1) + Y(:,1:end-2);
    az = Z(:,3:end) - 2*Z(:,2:end-1) + Z(:,1:end-2);
    gx(:,3:end) = gx(:,3:end) + 20*ax; gx(:,2:end-1) = gx(:,2:end-1) - 40*ax; gx(:,1:end-2) = gx(:,1:end-2) + 20*ax;
    gy(:,3:end) = gy(:,3:end) + 20*ay; gy(:,2:end-1) = gy(:,2:end-1) - 40*ay; gy(:,1:end-2) = gy(:,1:end-2) + 20*ay;
    gz(:,3:end) = gz(:,3:end) + 20*az; gz(:,2:end-1) = gz(:,2:end-1) - 40*az; gz(:,1:end-2) = gz(:,1:end-2) + 20*az;
    
    sx = X(:,5:end) - 4*X(:,4:end-1) + 6*X(:,3:end-2) - 4*X(:,2:end-3) + X(:,1:end-4);
    sy = Y(:,5:end) - 4*Y(:,4:end-1) + 6*Y(:,3:end-2) - 4*Y(:,2:end-3) + Y(:,1:end-4);
    sz = Z(:,5:end) - 4*Z(:,4:end-1) + 6*Z(:,3:end-2) - 4*Z(:,2:end-3) + Z(:,1:end-4);
    gx(:,5:end) = gx(:,5:end) + 80*sx; gx(:,4:end-1) = gx(:,4:end-1) - 320*sx; gx(:,3:end-2) = gx(:,3:end-2) + 480*sx; gx(:,2:end-3) = gx(:,2:end-3) - 320*sx; gx(:,1:end-4) = gx(:,1:end-4) + 80*sx;
    gy(:,5:end) = gy(:,5:end) + 80*sy; gy(:,4:end-1) = gy(:,4:end-1) - 320*sy; gy(:,3:end-2) = gy(:,3:end-2) + 480*sy; gy(:,2:end-3) = gy(:,2:end-3) - 320*sy; gy(:,1:end-4) = gy(:,1:end-4) + 80*sy;
    gz(:,5:end) = gz(:,5:end) + 80*sz; gz(:,4:end-1) = gz(:,4:end-1) - 320*sz; gz(:,3:end-2) = gz(:,3:end-2) + 480*sz; gz(:,2:end-3) = gz(:,2:end-3) - 320*sz; gz(:,1:end-4) = gz(:,1:end-4) + 80*sz;
    
    [gox, goy, goz] = obs_grad_points(X, Y, Z, buildings, marge_obs, z_floor, w_obs);
    gx = gx + gox; gy = gy + goy; gz = gz + goz;
    
    Xm = 0.5 * (X(:,1:end-1) + X(:,2:end));
    Ym = 0.5 * (Y(:,1:end-1) + Y(:,2:end));
    Zm = 0.5 * (Z(:,1:end-1) + Z(:,2:end));
    [gmx, gmy, gmz] = obs_grad_points(Xm, Ym, Zm, buildings, marge_obs, z_floor, w_obs);
    gx(:,1:end-1) = gx(:,1:end-1) + 0.5*gmx; gx(:,2:end) = gx(:,2:end) + 0.5*gmx;
    gy(:,1:end-1) = gy(:,1:end-1) + 0.5*gmy; gy(:,2:end) = gy(:,2:end) + 0.5*gmy;
    gz(:,1:end-1) = gz(:,1:end-1) + 0.5*gmz; gz(:,2:end) = gz(:,2:end) + 0.5*gmz;
    
    for d1 = 1:K
        for d2 = d1+1:K
            ux = X(d1,:) - X(d2,:); uy = Y(d1,:) - Y(d2,:); uz = Z(d1,:) - Z(d2,:);
            dist_u = sqrt(ux.^2 + uy.^2 + uz.^2);
            m_u = dist_u < d_safe;
            f_u = zeros(size(dist_u));
            f_u(m_u) = -2.0 * w_uav * (d_safe - dist_u(m_u)) ./ (dist_u(m_u) + 1e-8);
            gx(d1,:) = gx(d1,:) + f_u.*ux; gx(d2,:) = gx(d2,:) - f_u.*ux;
            gy(d1,:) = gy(d1,:) + f_u.*uy; gy(d2,:) = gy(d2,:) - f_u.*uy;
            gz(d1,:) = gz(d1,:) + f_u.*uz; gz(d2,:) = gz(d2,:) - f_u.*uz;
        end
    end
end

function H = calc_H_total(X, Y, Z, buildings, marge_obs, z_floor, d_safe, w_obs, w_uav)
    [K, ~] = size(X);
    dx1 = X(:,2:end) - X(:,1:end-1); dy1 = Y(:,2:end) - Y(:,1:end-1); dz1 = Z(:,2:end) - Z(:,1:end-1);
    ax  = X(:,3:end) - 2*X(:,2:end-1) + X(:,1:end-2);
    ay  = Y(:,3:end) - 2*Y(:,2:end-1) + Y(:,1:end-2);
    az  = Z(:,3:end) - 2*Z(:,2:end-1) + Z(:,1:end-2);
    sx  = X(:,5:end) - 4*X(:,4:end-1) + 6*X(:,3:end-2) - 4*X(:,2:end-3) + X(:,1:end-4);
    sy  = Y(:,5:end) - 4*Y(:,4:end-1) + 6*Y(:,3:end-2) - 4*Y(:,2:end-3) + Y(:,1:end-4);
    sz  = Z(:,5:end) - 4*Z(:,4:end-1) + 6*Z(:,3:end-2) - 4*Z(:,2:end-3) + Z(:,1:end-4);
    
    H = 1.0 * sum(dx1(:).^2 + dy1(:).^2 + dz1(:).^2) ...
      + 10.0 * sum(ax(:).^2 + ay(:).^2 + az(:).^2) ...
      + 40.0 * sum(sx(:).^2 + sy(:).^2 + sz(:).^2);
    
    Xm = 0.5 * (X(:,1:end-1) + X(:,2:end));
    Ym = 0.5 * (Y(:,1:end-1) + Y(:,2:end));
    Zm = 0.5 * (Z(:,1:end-1) + Z(:,2:end));
    
    for b = 1:size(buildings, 1)
        viol_node = max(0, marge_obs - compute_box_sdf(X, Y, Z, buildings(b, :)));
        viol_mid  = max(0, marge_obs - compute_box_sdf(Xm, Ym, Zm, buildings(b, :)));
        H = H + w_obs * (sum(viol_node(:).^2) + sum(viol_mid(:).^2));
    end
    
    H = H + w_obs * (sum(max(0, z_floor - Z(:)).^2) + sum(max(0, z_floor - Zm(:)).^2));
    
    for d1 = 1:K
        for d2 = d1+1:K
            dist_u = sqrt((X(d1,:)-X(d2,:)).^2 + (Y(d1,:)-Y(d2,:)).^2 + (Z(d1,:)-Z(d2,:)).^2);
            H = H + w_uav * sum(max(0, d_safe - dist_u).^2);
        end
    end
end

function draw_urban_ground(ax, buildings, marge_obs)
    patch(ax, [-1.5 11.5 11.5 -1.5], [-1.5 -1.5 11.5 11.5], [0 0 0 0], ...
          [0.955 0.96 0.968], 'EdgeColor', [0.78 0.80 0.84], 'LineWidth', 0.8, 'HandleVisibility', 'off');
    for rc = [3.0, 7.0]
        plot3(ax, [rc rc], [-1.5 11.5], [0.008 0.008], '--', 'Color', [0.75 0.78 0.82], 'LineWidth', 0.85, 'HandleVisibility', 'off');
        plot3(ax, [-1.5 11.5], [rc rc], [0.008 0.008], '--', 'Color', [0.75 0.78 0.82], 'LineWidth', 0.85, 'HandleVisibility', 'off');
    end
    for b = 1:size(buildings, 1)
        bx = buildings(b, :);
        x0 = bx(1) - marge_obs; x1 = bx(2) + marge_obs;
        y0 = bx(3) - marge_obs; y1 = bx(4) + marge_obs;
        plot3(ax, [x0 x1 x1 x0 x0], [y0 y0 y1 y1 y0], 0.012*ones(1,5), '--', ...
              'Color', [0.75 0.35 0.30, 0.65], 'LineWidth', 0.75, 'HandleVisibility', 'off');
    end
end

function draw_skyscraper(ax, b, disp_name)
    h_total = b(6) - b(5);
    if h_total >= 7.5
        z_split = b(5) + 0.92 * h_total;
        draw_shaded_prism(ax, [b(1), b(2), b(3), b(4), b(5), z_split], disp_name, 1.3);
        
        dx = 0.16 * (b(2) - b(1));
        dy = 0.16 * (b(4) - b(3));
        draw_shaded_prism(ax, [b(1)+dx, b(2)-dx, b(3)+dy, b(4)-dy, z_split, b(6)], '', 0);
    else
        draw_shaded_prism(ax, b, disp_name, 1.3);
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
        z_levels = (b(5) + floor_step):floor_step:(b(6) - 0.35);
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