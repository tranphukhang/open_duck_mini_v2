%% Body Orientation - Roll, Pitch, Yaw and Reference
% Place this script in: main paper/matlab/
% One MATLAB figure. No automatic saving.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [];       % [start end] in s; [] = entire simulation
x_range = [];          % Time axis limits [min max] in s
y_range = [-4 3.2];          % Angle axis limits [min max] in deg
reference_angle = 0;  % Common reference for roll, pitch and yaw (deg)

font_name = 'Arial';
font_size = 12;
line_width = 1.5;
roll_color = [0 0.4470 0.7410];
pitch_color = [1 0 0];
yaw_color = [0.9290 0.6940 0.1250];
reference_color = [0.20 0.20 0.20];

%% 2. Read control CSV
script_dir = fileparts(mfilename('fullpath'));
case_dir = fullfile(script_dir, '..', 'results', case_name);
files = dir(fullfile(case_dir, '*_control.csv'));
assert(numel(files) == 1, ...
    'Expected exactly one *_control.csv in: %s', case_dir);
D = readtable(fullfile(case_dir, files(1).name));
required = {'t_end_s','rpy_deg_roll','rpy_deg_pitch','rpy_deg_yaw'};
assert(all(ismember(required,D.Properties.VariableNames)), ...
    'Missing required orientation columns in control CSV.');

%% 3. Extract orientation data (deg)
% Euler angles are measured at t_end_s and already stored in degrees.
t = D.t_end_s;
idx = true(size(t));
if ~isempty(time_range)
    assert(numel(time_range) == 2 && time_range(2) > time_range(1), ...
        'time_range must be [start end] or [].');
    idx = t >= time_range(1)-1e-8 & t <= time_range(2)+1e-8;
end
assert(nnz(idx) >= 2, 'Not enough samples in selected interval.');
t = t(idx);
roll = D.rpy_deg_roll(idx);
pitch = D.rpy_deg_pitch(idx);
yaw = D.rpy_deg_yaw(idx);
reference = reference_angle * ones(size(t));
assert(all(isfinite([t; roll; pitch; yaw; reference])), ...
    'Non-finite time or orientation data.');

%% 4. Plot body orientation
figure('Name','Body orientation','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, roll, '-', 'Color',roll_color,'LineWidth',line_width);
plot(t, pitch, '-', 'Color',pitch_color,'LineWidth',line_width);
plot(t, yaw, '-', 'Color',yaw_color,'LineWidth',line_width);
plot(t, reference, '--', 'Color',reference_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Angle (deg)');
legend('Roll','Pitch','Yaw','Reference', ...
    'Location','best', ...
    'Orientation','horizontal', ...
    'NumColumns',2, ...
    'FontName','Arial', ...
    'FontSize',12);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(y_range), ylim(y_range); end
hold off;
