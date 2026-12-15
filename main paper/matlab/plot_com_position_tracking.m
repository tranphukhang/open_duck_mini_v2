%% Planned and Actual CoM Position - CoM Tracking
% Place this script in: main paper/matlab/
% Figure 1: actual XY trajectories (each curve uses its own x coordinate).
% Figure 2: CoM z position versus time.
% All positions are in m. No automatic saving or filtering.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [];       % [start end] in s; [] = entire simulation

xy_x_range = [];       % Figure 1: x limits in m
xy_y_range = [-0.022 0.014];       % Figure 1: y limits in m
z_time_range = [];     % Figure 2: time axis limits in s
z_range = [0.176 0.184];          % Figure 2: z limits in m
relative_x = false;    % true: subtract initial planned x from BOTH curves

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
required = {'t_end_s','com_ref_x','com_ref_y','com_ref_z', ...
    'com_x','com_y','com_z'};
assert(all(ismember(required,D.Properties.VariableNames)), ...
    'Missing required CoM position columns in control CSV.');

%% 3. Extract CoM position (m)
% Planned and actual positions are logged at t_end_s in the world frame.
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
x_plan = D.com_ref_x(idx);
y_plan = D.com_ref_y(idx);
z_plan = D.com_ref_z(idx);
x_actual = D.com_x(idx);
y_actual = D.com_y(idx);
z_actual = D.com_z(idx);
assert(all(isfinite([t; x_plan; y_plan; z_plan; ...
    x_actual; y_actual; z_actual])), 'Non-finite CoM position data.');

if relative_x
    x0 = x_plan(1);
    x_plan = x_plan - x0;
    x_actual = x_actual - x0;
end

%% 4. Figure 1 - CoM trajectory in the xy plane
figure('Name','CoM trajectory in xy','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(x_plan, y_plan, '--', 'Color',planned_color,'LineWidth',line_width);
plot(x_actual, y_actual, '-', 'Color',actual_color,'LineWidth',line_width);
xlabel('Position x (m)');
ylabel('Position y (m)');
legend('Planned CoM','Actual CoM', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(xy_x_range), xlim(xy_x_range); end
if ~isempty(xy_y_range), ylim(xy_y_range); end
hold off;

%% 5. Figure 2 - CoM z position versus time
figure('Name','CoM z position tracking','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, z_plan, '--', 'Color',planned_color,'LineWidth',line_width);
plot(t, z_actual, '-', 'Color',actual_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Position z (m)');
legend('Planned CoM','Actual CoM', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(z_time_range), xlim(z_time_range); end
if ~isempty(z_range), ylim(z_range); end
hold off;
