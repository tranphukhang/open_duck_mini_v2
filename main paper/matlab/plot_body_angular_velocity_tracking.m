%% Reference and Actual Body Angular Velocity - Tracking
% Place this script in: main paper/matlab/
% Three separate figures: x, y and z angular velocity versus time.
% Angular velocities in rad/s, time in s. No automatic saving or filtering.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [];       % [start end] in s; [] = entire simulation
x_range = [];          % Time axis limits in s, shared by all figures
wx_range = [-1.1 0.97];         % x angular velocity limits in rad/s
wy_range = [-0.35 0.76];         % y angular velocity limits in rad/s
wz_range = [-0.7 0.46];         % z angular velocity limits in rad/s

font_name = 'Arial';
font_size = 12;
line_width = 1.5;
reference_color = [0.20 0.20 0.20];
actual_color = [1 0 0];

% SRBD reference angular velocity in world frame (rad/s).
% Both standing and walking references use zero in all three axes.
omega_reference = [0 0 0];

%% 2. Read control CSV
script_dir = fileparts(mfilename('fullpath'));
case_dir = fullfile(script_dir, '..', 'results', case_name);
files = dir(fullfile(case_dir, '*_control.csv'));
assert(numel(files) == 1, ...
    'Expected exactly one *_control.csv in: %s', case_dir);
D = readtable(fullfile(case_dir, files(1).name));
required = {'t_end_s','omega_x','omega_y','omega_z'};
assert(all(ismember(required,D.Properties.VariableNames)), ...
    'Missing required angular velocity columns in control CSV.');

%% 3. Extract body angular velocity (rad/s)
% Actual angular velocity is logged at t_end_s in the world frame.
% The reference is prescribed by SRBD, not a separate logged CSV signal.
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
assert(isnumeric(omega_reference) && numel(omega_reference) == 3 && ...
    all(isfinite(omega_reference(:))), ...
    'omega_reference must be a finite three-component vector.');
wx_ref = repmat(omega_reference(1),size(t));
wy_ref = repmat(omega_reference(2),size(t));
wz_ref = repmat(omega_reference(3),size(t));
wx_actual = D.omega_x(idx);
wy_actual = D.omega_y(idx);
wz_actual = D.omega_z(idx);
assert(all(isfinite([t; wx_ref; wy_ref; wz_ref; ...
    wx_actual; wy_actual; wz_actual])), 'Non-finite angular velocity data.');

%% 4. Figure 1 - Body x angular velocity
figure('Name','Body x angular velocity tracking','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, wx_ref, '--', 'Color',reference_color,'LineWidth',line_width);
plot(t, wx_actual, '-', 'Color',actual_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Angular Velocity X (rad/s)');
legend('Reference Angular Velocity','Actual Angular Velocity', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(wx_range), ylim(wx_range); end
hold off;

%% 5. Figure 2 - Body y angular velocity
figure('Name','Body y angular velocity tracking','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, wy_ref, '--', 'Color',reference_color,'LineWidth',line_width);
plot(t, wy_actual, '-', 'Color',actual_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Angular Velocity Y (rad/s)');
legend('Reference Angular Velocity','Actual Angular Velocity', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(wy_range), ylim(wy_range); end
hold off;

%% 6. Figure 3 - Body z angular velocity
figure('Name','Body z angular velocity tracking','NumberTitle','off','Color','w');
hold on; grid on; box on;
plot(t, wz_ref, '--', 'Color',reference_color,'LineWidth',line_width);
plot(t, wz_actual, '-', 'Color',actual_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Angular Velocity Z (rad/s)');
legend('Reference Angular Velocity','Actual Angular Velocity', ...
    'Location','best','Orientation','vertical', ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(wz_range), ylim(wz_range); end
hold off;
