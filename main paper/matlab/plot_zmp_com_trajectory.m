%% ZMP and CoM trajectory - Motion Planning
% Place this script in: main paper/matlab/
% Only plots data; no files are saved automatically.
clear; clc; close all;

%% 1. Settings (edit here)
case_name = 'scenario_1';
time_range = [4.8 6.0];  % [start end] in s; [] = entire walking phase
x_range = [];            % [xmin xmax] in mm; [] = automatic limits
y_range = [-70 100];            % [ymin ymax] in mm; [] = automatic limits
relative_x = false;       % true: shift the common X origin to zero
use_common_x = true;      % true: all Y curves vs planned CoM X
                          % false: each curve uses its own X coordinate

%% 2. Read control CSV
script_dir = fileparts(mfilename('fullpath'));
case_dir = fullfile(script_dir, '..', 'results', case_name);
files = dir(fullfile(case_dir, '*_control.csv'));
assert(numel(files) == 1, ...
    'Expected exactly one *_control.csv in: %s', case_dir);
D = readtable(fullfile(case_dir, files(1).name));

% CSV positions are sampled at t_end_s. Exclude initial standing.
t = D.t_end_s;
if ismember('mode', D.Properties.VariableNames)
    idx = strcmp(string(D.mode), 'walking');
else
    idx = D.step >= 0;
end
if ~isempty(time_range)
    assert(numel(time_range) == 2 && time_range(2) > time_range(1), ...
        'time_range must be [start end] or [].');
    idx = idx & t >= time_range(1)-1e-8 & t <= time_range(2)+1e-8;
end
assert(nnz(idx) >= 2, 'Not enough walking samples in selected interval.');

%% 3. Extract positions (m -> mm)
x_ref = 1000 * D.zmp_ref_x(idx);
y_ref = 1000 * D.zmp_ref_y(idx);
x_zmp = 1000 * D.zmp_x(idx);
y_zmp = 1000 * D.zmp_y(idx);
x_com = 1000 * D.com_ref_x(idx);
y_com = 1000 * D.com_ref_y(idx);

if use_common_x
    x_ref = x_com;
    x_zmp = x_com;
end
if relative_x
    x0 = x_com(1);  % same origin for all curves
    x_ref = x_ref - x0;
    x_zmp = x_zmp - x0;
    x_com = x_com - x0;
end

%% 4. Plot (native MATLAB figure; manually editable)
figure('Color','w');
hold on; grid on; box on;

plot(x_ref, y_ref, '--', 'Color',[0.20 0.20 0.20], 'LineWidth',1.5);
plot(x_zmp, y_zmp, '-',  'Color',[0 0.4470 0.7410], 'LineWidth',1.5);
plot(x_com, y_com, '-',  'Color',[1 0 0], 'LineWidth',1.5);

xlabel('x (mm)');
ylabel('y (mm)');
legend('Reference ZMP','Planned ZMP','Planned CoM', ...
    'Location','best','Orientation','vertical', ...
    'FontName','Arial','FontSize',12);
set(gca,'FontName','Arial','FontSize',12, ...
    'LineWidth',0.8,'Color','w');
axis tight;
if ~isempty(x_range)
    xlim(x_range);
end
if ~isempty(y_range)
    ylim(y_range);
end
hold off;
