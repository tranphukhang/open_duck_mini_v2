%% Planned and Actual CoM Velocity - CoM Tracking
% Place this script in: main paper/matlab/
% Three separate figures: x, y and z linear velocity versus time.
% Velocities in m/s, time in s. No automatic saving or filtering.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [];       % [start end] in s; [] = entire simulation
x_range = [];          % Time axis limits in s, shared by all figures
vx_range = [-0.04 0.12];         % x velocity limits in m/s
vy_range = [-0.27 0.32];         % y velocity limits in m/s
vz_range = [-0.09 0.13];         % z velocity limits in m/s

font_name = 'Arial';
font_size = 12;
line_width = 1.5;
planned_color = [0.20 0.20 0.20];
actual_color = [1 0 0];

%% 2. Read control CSV
script_dir = fileparts(mfilename('fullpath'));
case_dir = fullfile(script_dir, '..', 'results', case_name);
files = dir(fullfile(case_dir, '*_control.csv'));
assert(numel(files) == 1, ...
    'Expected exactly one *_control.csv in: %s', case_dir);
D = readtable(fullfile(case_dir, files(1).name));
required = {'t_end_s','vel_ref_x','vel_ref_y','vel_ref_z', ...
    'vel_x','vel_y','vel_z'};
assert(all(ismember(required,D.Properties.VariableNames)), ...
    'Missing required CoM velocity columns in control CSV.');

%% 3. Extract CoM linear velocity (m/s)
% Both planned and actual velocities correspond to t_end_s in world frame.
t = D.t_end_s;
idx = true(size(t));
if ~isempty(time_range)
    assert(numel(time_range) == 2 && all(isfinite(time_range)) && ...
        time_range(2) > time_range(1), ...
        'time_range must be [start end] or [].');
    idx = t >= time_range(1)-1e-8 & t <= time_range(2)+1e-8;
end
assert(nnz(idx) >= 2, 'Not enough samples in selected interval.');
t = t(idx);
vx_plan = D.vel_ref_x(idx);
vy_plan = D.vel_ref_y(idx);
vz_plan = D.vel_ref_z(idx);
vx_actual = D.vel_x(idx);
vy_actual = D.vel_y(idx);
vz_actual = D.vel_z(idx);
assert(all(isfinite([t; vx_plan; vy_plan; vz_plan; ...
    vx_actual; vy_actual; vz_actual])), 'Non-finite CoM velocity data.');

%% 4. Figure 1 - CoM x velocity
figure('Name','CoM x velocity tracking','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, vx_plan, '--', 'Color',planned_color,'LineWidth',line_width);
plot(t, vx_actual, '-', 'Color',actual_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Velocity x (m/s)');
legend('Planned CoM','Actual CoM', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(vx_range), ylim(vx_range); end
hold off;

%% 5. Figure 2 - CoM y velocity
figure('Name','CoM y velocity tracking','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, vy_plan, '--', 'Color',planned_color,'LineWidth',line_width);
plot(t, vy_actual, '-', 'Color',actual_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Velocity y (m/s)');
legend('Planned CoM','Actual CoM', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(vy_range), ylim(vy_range); end
hold off;

%% 6. Figure 3 - CoM z velocity
figure('Name','CoM z velocity tracking','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, vz_plan, '--', 'Color',planned_color,'LineWidth',line_width);
plot(t, vz_actual, '-', 'Color',actual_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Velocity z (m/s)');
legend('Planned CoM','Actual CoM', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(vz_range), ylim(vz_range); end
hold off;
