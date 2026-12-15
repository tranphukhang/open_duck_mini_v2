%% MPC Contact Moments - Left and Right Legs
% Place this script in: main paper/matlab/
% Optimal contact moments at F, expressed in the contact frame, in N*m.
% M_x = 0 by the line-contact model; only M_y and M_z are plotted.
% Two separate figures. No filtering or automatic saving.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [];       % [start end] in s; [] = entire simulation
x_range = [];          % Time axis limits in s, shared by both figures
left_moment_range = [-0.56 0.46]; % Moment axis limits for left leg (N*m)
right_moment_range = [-0.56 0.45]; % Moment axis limits for right leg (N*m)

font_name = 'Arial';
font_size = 12;
line_width = 1.5;
my_color = [0 0.4470 0.7410];       % Blue
mz_color = [1 0 0];                % Red
legend_location = 'best';
legend_columns = 2;

%% 2. Read control CSV
script_dir = fileparts(mfilename('fullpath'));
case_dir = fullfile(script_dir, '..', 'results', case_name);
files = dir(fullfile(case_dir, '*_control.csv'));
assert(numel(files) == 1, ...
    'Expected exactly one *_control.csv in: %s', case_dir);
D = readtable(fullfile(case_dir, files(1).name));
required = {'t_start_s','t_end_s', ...
    'w_cmd_F_L_my','w_cmd_F_L_mz', ...
    'w_cmd_F_R_my','w_cmd_F_R_mz'};
assert(all(ismember(required,D.Properties.VariableNames)), ...
    'Missing required MPC contact moment columns in control CSV.');

%% 3. Extract MPC moment commands (N*m)
% Each command belongs to [t_start_s, t_end_s), not t_end_s alone.
% Use stairs to preserve the zero-order hold of the MPC output.
t0 = D.t_start_s;
t1 = D.t_end_s;
M_left = [D.w_cmd_F_L_my, D.w_cmd_F_L_mz];
M_right = [D.w_cmd_F_R_my, D.w_cmd_F_R_mz];
assert(~isempty(t0) && all(isfinite([t0; t1; M_left(:); M_right(:)])), ...
    'Empty or non-finite MPC moment data.');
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
assert(any(idx), 'No moment samples in selected time range.');
t = t0(idx);
t(1) = lo;
t = [t; hi];
M_left = M_left(idx,:);
M_right = M_right(idx,:);
M_left = [M_left; M_left(end,:)];
M_right = [M_right; M_right(end,:)];

%% 4. Figure 1 - Left leg
figure('Name','MPC contact moments - Left leg','NumberTitle','off','Color','w');
hold on; grid on; box on;
stairs(t,M_left(:,1),'Color',my_color,'LineWidth',line_width);
stairs(t,M_left(:,2),'Color',mz_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Moment - Left Leg (Nm)');
legend('M_y','M_z', ...
    'Location',legend_location,'Orientation','horizontal', ...
    'NumColumns',legend_columns,'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(left_moment_range), ylim(left_moment_range); end
hold off;

%% 5. Figure 2 - Right leg
figure('Name','MPC contact moments - Right leg','NumberTitle','off','Color','w');
hold on; grid on; box on;
stairs(t,M_right(:,1),'Color',my_color,'LineWidth',line_width);
stairs(t,M_right(:,2),'Color',mz_color,'LineWidth',line_width);
xlabel('Time (s)');
ylabel('Moment - Right Leg (Nm)');
legend('M_y','M_z', ...
    'Location',legend_location,'Orientation','horizontal', ...
    'NumColumns',legend_columns,'FontName',font_name,'FontSize',font_size);
set(gca,'FontName',font_name,'FontSize',font_size, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range), xlim(x_range); end
if ~isempty(right_moment_range), ylim(right_moment_range); end
hold off;
