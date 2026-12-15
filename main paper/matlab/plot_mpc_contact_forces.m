%% MPC Contact Forces - Left and Right Legs
% Place this script in: main paper/matlab/
% Optimal contact forces at F, expressed in the contact frame, in N.
% Two separate figures. No filtering or automatic saving.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [];       % [start end] in s; [] = entire simulation
x_range = [];          % Time axis limits in s, shared by both figures
left_force_range = [-12 22]; % Force axis limits for left leg (N)
right_force_range = [-4 26]; % Force axis limits for right leg (N)

font_name = 'Arial';
font_size = 12;
line_width = 1.5;
fx_color = [0 0.4470 0.7410];       % Blue
fy_color = [1 0 0];                % Red
fz_color = [0.9290 0.6940 0.1250];  % Gold
legend_location = 'best';
legend_columns = 3;

%% 2. Read control CSV
script_dir = fileparts(mfilename('fullpath'));
case_dir = fullfile(script_dir, '..', 'results', case_name);
files = dir(fullfile(case_dir, '*_control.csv'));
assert(numel(files) == 1, ...
    'Expected exactly one *_control.csv in: %s', case_dir);
D = readtable(fullfile(case_dir, files(1).name));
required = {'t_start_s','t_end_s', ...
    'w_cmd_F_L_fx','w_cmd_F_L_fy','w_cmd_F_L_fz', ...
    'w_cmd_F_R_fx','w_cmd_F_R_fy','w_cmd_F_R_fz'};
assert(all(ismember(required,D.Properties.VariableNames)), ...
    'Missing required MPC contact force columns in control CSV.');

%% 3. Extract MPC force commands (N)
% Each command belongs to [t_start_s, t_end_s), not t_end_s alone.
% Use stairs to preserve the zero-order hold of the MPC output.
t0 = D.t_start_s;
t1 = D.t_end_s;
F_left = [D.w_cmd_F_L_fx, D.w_cmd_F_L_fy, D.w_cmd_F_L_fz];
F_right = [D.w_cmd_F_R_fx, D.w_cmd_F_R_fy, D.w_cmd_F_R_fz];
assert(~isempty(t0) && all(isfinite([t0; t1; F_left(:); F_right(:)])), ...
    'Empty or non-finite MPC force data.');
assert(all(t1 > t0) && all(diff(t0) > 0) && ...
    all(abs(t0(2:end)-t1(1:end-1)) < 1e-7), ...
    'Invalid or discontinuous control intervals.');
lo = t0(1);
hi = t1(end);
if ~isempty(time_range)
    assert(numel(time_range) == 2 && all(isfinite(time_range)) && ...
        time_range(2) > time_range(1), ...
        'time_range must be [start end] or [].');
    lo = max(lo,time_range(1));
    hi = min(hi,time_range(2));
end
assert(hi > lo, 'Selected time range does not overlap simulation.');
idx = t1 > lo+1e-9 & t0 < hi-1e-9;
assert(any(idx), 'No force samples in selected time range.');
t = t0(idx);
t(1) = lo;
t = [t; hi];
F_left = F_left(idx,:);
F_right = F_right(idx,:);
F_left = [F_left; F_left(end,:)];
F_right = [F_right; F_right(end,:)];

%% 4. Figure 1 - Left leg
figure('Name','MPC contact forces - Left leg','NumberTitle','off','Color','w');
hold on; grid on; box on;
stairs(t,F_left(:,1),'Color',fx_color,'LineWidth',line_width);
stairs(t,F_left(:,2),'Color',fy_color,'LineWidth',line_width);
stairs(t,F_left(:,3),'Color',fz_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Force - Left Leg (N)');
legend('F_x','F_y','F_z', ...
    'Location',legend_location,'Orientation','horizontal', ...
    'NumColumns',legend_columns,'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(left_force_range), ylim(left_force_range); end
hold off;

%% 5. Figure 2 - Right leg
figure('Name','MPC contact forces - Right leg','NumberTitle','off','Color','w');
hold on; grid on; box on;
stairs(t,F_right(:,1),'Color',fx_color,'LineWidth',line_width);
stairs(t,F_right(:,2),'Color',fy_color,'LineWidth',line_width);
stairs(t,F_right(:,3),'Color',fz_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Force - Right Leg (N)');
legend('F_x','F_y','F_z', ...
    'Location',legend_location,'Orientation','horizontal', ...
    'NumColumns',legend_columns,'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(right_force_range), ylim(right_force_range); end
hold off;
