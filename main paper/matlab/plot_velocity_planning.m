%% Reference and Planned Velocity - Motion Planning
% Place this script in: main paper/matlab/
% Two independent MATLAB figures. No automatic saving.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [];       % [start end] in s; [] = entire simulation
x_range = [];          % Time axis limits [min max] in s
vx_range = [-0.005 0.065];         % y-axis limits for vx [min max] in m/s
vy_range = [-0.2 0.25];         % y-axis limits for vy [min max] in m/s
vy_command = 0;        % Nominal lateral velocity command (m/s)

font_name = 'Arial';
font_size = 12;
line_width = 1.5;
reference_color = [0.20 0.20 0.20];
planned_color = [1 0 0];

%% 2. Read control CSV
script_dir = fileparts(mfilename('fullpath'));
case_dir = fullfile(script_dir, '..', 'results', case_name);
files = dir(fullfile(case_dir, '*_control.csv'));
assert(numel(files) == 1, ...
    'Expected exactly one *_control.csv in: %s', case_dir);
D = readtable(fullfile(case_dir, files(1).name));
required = {'t_end_s','vx_command_mps','vel_ref_x','vel_ref_y'};
assert(all(ismember(required,D.Properties.VariableNames)), ...
    'Missing required velocity columns in control CSV.');

%% 3. Extract velocity data (m/s)
% Both command and planned CoM velocity are logged at t_end_s.
t = D.t_end_s;
idx = true(size(t));
if ~isempty(time_range)
    assert(numel(time_range) == 2 && time_range(2) > time_range(1), ...
        'time_range must be [start end] or [].');
    idx = t >= time_range(1)-1e-8 & t <= time_range(2)+1e-8;
end
assert(nnz(idx) >= 2, 'Not enough samples in selected interval.');
t = t(idx);
vx_ref = D.vx_command_mps(idx);
vx_plan = D.vel_ref_x(idx);
vy_plan = D.vel_ref_y(idx);
% The current forward-walking scenario has no lateral velocity command.
% Use an explicit lateral command column if available in future logs.
if ismember('vy_command_mps', D.Properties.VariableNames)
    vy_ref = D.vy_command_mps(idx);
else
    vy_ref = vy_command * ones(size(t));
end
assert(all(isfinite([t; vx_ref; vx_plan; vy_ref; vy_plan])), ...
    'Non-finite time or velocity data.');

%% 4. Figure 1 - x velocity
figure('Name','x velocity planning','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, vx_ref, '--', 'Color',reference_color,'LineWidth',line_width);
plot(t, vx_plan, '-', 'Color',planned_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Velocity x (m/s)');
legend('Reference Velocity','Planned Velocity', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(vx_range), ylim(vx_range); end
hold off;

%% 5. Figure 2 - y velocity
figure('Name','y velocity planning','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, vy_ref, '--', 'Color',reference_color,'LineWidth',line_width);
plot(t, vy_plan, '-', 'Color',planned_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Velocity y (m/s)');
legend('Reference Velocity','Planned Velocity', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(vy_range), ylim(vy_range); end
hold off;
