%% Actual Joint Torques - Left and Right Legs
% Place in: main paper/matlab/
% Actual actuator torque from physics CSV (N*m), not MPC contact moments.
% Two separate figures; native physics samples; no filtering or saving.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [];         % [start end] (s); [] = entire simulation
x_range = [];            % Shared time axis limits (s)
left_torque_range = [-3.2 3.2];  % Left leg torque axis limits (N*m)
right_torque_range = [-4 2.3]; % Right leg torque axis limits (N*m)

font_name = 'Arial';
font_size = 12;
line_width = 1.5;
hip_yaw_color   = [0 0.4470 0.7410];      % Blue
hip_roll_color  = [1 0 0];                 % Red
hip_pitch_color = [0.9290 0.6940 0.1250]; % Gold
knee_color      = [0.4940 0.1840 0.5560]; % Purple
ankle_color     = [0.4660 0.6740 0.1880]; % Green
legend_location = 'best';
legend_columns = 3;

%% 2. Read physics CSV
script_dir = fileparts(mfilename('fullpath'));
case_dir = fullfile(script_dir, '..', 'results', case_name);
files = dir(fullfile(case_dir, '*_physics.csv'));
assert(numel(files) == 1, ...
    'Expected exactly one *_physics.csv in: %s', case_dir);
file = fullfile(case_dir, files(1).name);
joints = {'hip_yaw','hip_roll','hip_pitch','knee','ankle'};
labels = {'Hip yaw','Hip roll','Hip pitch','Knee','Ankle'};
left_cols = strcat('tau_actual_L_', joints);
right_cols = strcat('tau_actual_R_', joints);
required = [{'t_end_s'}, left_cols, right_cols];
opts = detectImportOptions(file);
assert(all(ismember(required, opts.VariableNames)), ...
    'Missing required actual joint torque columns in physics CSV.');
opts.SelectedVariableNames = required;
D = readtable(file, opts);

%% 3. Extract actual joint torques (N*m)
t = D.t_end_s;
T_left = D{:,left_cols};
T_right = D{:,right_cols};
assert(~isempty(t) && all(isfinite([t; T_left(:); T_right(:)])), ...
    'Empty or non-finite torque data.');
assert(all(diff(t)>0), 'Physics timestamps must increase strictly.');
if ~isempty(time_range)
    assert(numel(time_range)==2 && all(isfinite(time_range)) && ...
        time_range(2)>time_range(1), 'time_range must be [start end] or [].');
    idx = t >= time_range(1)-1e-9 & t <= time_range(2)+1e-9;
    assert(any(idx), 'No torque samples in selected time range.');
    t = t(idx);
    T_left = T_left(idx,:);
    T_right = T_right(idx,:);
end
colors = [hip_yaw_color; hip_roll_color; hip_pitch_color; knee_color; ankle_color];

%% 4. Figure 1 - Left leg
figure('Name','Joint torques - Left leg','NumberTitle','off','Color','w');
hold on; grid on; box on;
for j = 1:numel(joints)
    plot(t,T_left(:,j),'Color',colors(j,:),'LineWidth',line_width);
end
xlabel('Time (s)');
ylabel('Joint Torque - Left Leg (Nm)');
legend('Hip Yaw','Hip Roll','Hip Pitch','Knee','Ankle', ...
    'Location',legend_location, ...
    'Orientation','horizontal', ...
    'NumColumns',legend_columns, ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size,'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(left_torque_range), ylim(left_torque_range); end
hold off;

%% 5. Figure 2 - Right leg
figure('Name','Joint torques - Right leg','NumberTitle','off','Color','w');
hold on; grid on; box on;
for j = 1:numel(joints)
    plot(t,T_right(:,j),'Color',colors(j,:),'LineWidth',line_width);
end
xlabel('Time (s)');
ylabel('Joint Torque - Right Leg (Nm)');
legend('Hip Yaw','Hip Roll','Hip Pitch','Knee','Ankle', ...
    'Location',legend_location, ...
    'Orientation','horizontal', ...
    'NumColumns',legend_columns, ...
    'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size,'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(right_torque_range), ylim(right_torque_range); end
hold off;
