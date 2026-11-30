clc;
clear;
close all;

% ============================================================
% WALKING LIMIT CYCLE - JOINT PHASE PORTRAITS
% One figure per joint; direct measured q and q_dot from CSV.
% ============================================================

%% LOAD DATA
script_dir = fileparts(mfilename('fullpath'));
log_dir = fullfile(script_dir, '..', 'log');

csv_candidates = dir(fullfile(log_dir, 'eval_*', ...
    'walking_limit_cycle.csv'));

if numel(csv_candidates) == 1
    csv_file = fullfile(csv_candidates(1).folder, ...
        csv_candidates(1).name);
else
    if ~isempty(csv_candidates)
        [~, newest_idx] = max([csv_candidates.datenum]);
        initial_file = fullfile(csv_candidates(newest_idx).folder, ...
            csv_candidates(newest_idx).name);
    elseif isfolder(log_dir)
        initial_file = fullfile(log_dir, 'walking_limit_cycle.csv');
    else
        initial_file = 'walking_limit_cycle.csv';
    end

    [csv_name, csv_folder] = uigetfile( ...
        {'*.csv', 'CSV files (*.csv)'}, ...
        'Select walking_limit_cycle.csv', initial_file);

    if isequal(csv_name, 0)
        error('No CSV file was selected.');
    end

    csv_file = fullfile(csv_folder, csv_name);
end

%% IMPORT DATA
joint_names = { ...
    'L_hip_yaw', 'L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', ...
    'R_hip_yaw', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle'};

joint_labels = { ...
    'Left Hip Yaw', 'Left Hip Roll', 'Left Hip Pitch', ...
    'Left Knee', 'Left Ankle', ...
    'Right Hip Yaw', 'Right Hip Roll', 'Right Hip Pitch', ...
    'Right Knee', 'Right Ankle'};

q_columns = strcat(joint_names, '_rad');
dq_columns = strcat(joint_names, '_rad_s');
required_columns = [{'time_s'}, q_columns, dq_columns];

opts = detectImportOptions(csv_file);
missing_columns = setdiff(required_columns, opts.VariableNames);
if ~isempty(missing_columns)
    error('Missing CSV columns: %s', strjoin(missing_columns, ', '));
end
opts.SelectedVariableNames = required_columns;
opts = setvartype(opts, required_columns, 'double');
data = readtable(csv_file, opts);

t = data.time_s;
q = data{:, q_columns};
dq = data{:, dq_columns};

%% PLOT SETTINGS

% Time window (s): [] = entire simulation, [0, 5] = first 5 s,
% [5, 10] = later walking period (exclude initial transient).
time_limits = [];

% Individual phase-plane limits. [] = automatic limits.
% Position limits in rad; velocity limits in rad/s.
x_limits = { ...
    [], ... % Left Hip Yaw
    [], ... % Left Hip Roll
    [], ... % Left Hip Pitch
    [], ... % Left Knee
    [], ... % Left Ankle
    [], ... % Right Hip Yaw
    [], ... % Right Hip Roll
    [], ... % Right Hip Pitch
    [], ... % Right Knee
    []  ... % Right Ankle
};

y_limits = { ...
    [], ... % Left Hip Yaw
    [], ... % Left Hip Roll
    [], ... % Left Hip Pitch
    [], ... % Left Knee
    [], ... % Left Ankle
    [], ... % Right Hip Yaw
    [], ... % Right Hip Roll
    [], ... % Right Hip Pitch
    [], ... % Right Knee
    []  ... % Right Ankle
};

fig_width  = 8;
fig_height = 8;
font_name   = 'Times New Roman';
font_axis   = 10;
font_label  = 11;
font_legend = 8;

% Left leg: blue; Right leg: red.
line_colors = {'b-', 'r-'};

%% SELECT TIME WINDOW
% Retain original row order and NaN reset markers; do not bridge gaps.
valid_time = isfinite(t);
if ~any(valid_time)
    error('CSV has no valid time samples.');
end
if isempty(time_limits)
    selected = valid_time;
else
    if numel(time_limits) ~= 2 || any(~isfinite(time_limits)) || ...
            time_limits(1) >= time_limits(2)
        error('time_limits must be [] or [t_start, t_end].');
    end
    selected = valid_time & t >= time_limits(1) & t <= time_limits(2);
end
if ~any(selected)
    error('No samples in the selected time window.');
end

% Mask, rather than remove, excluded and invalid samples.
q(~selected, :) = NaN;
dq(~selected, :) = NaN;

%% PLOT WALKING LIMIT CYCLES
for i = 1:numel(joint_names)

    side = 1 + (i > 5);
    valid_joint = isfinite(q(:, i)) & isfinite(dq(:, i));
    if nnz(valid_joint) < 2
        warning('Insufficient valid samples for %s.', joint_labels{i});
        continue;
    end

    % Mark invalid coordinates in both series to break the phase curve.
    qi = q(:, i);
    dqi = dq(:, i);
    qi(~valid_joint) = NaN;
    dqi(~valid_joint) = NaN;

    fig = figure( ...
        'Name', [joint_labels{i} ' - Walking Limit Cycle'], ...
        'NumberTitle', 'off', ...
        'Color', 'w', ...
        'Units', 'centimeters', ...
        'Position', [3 + mod(i-1, 3)*2, 3 + mod(i-1, 4), ...
                     fig_width, fig_height]);

    set(fig, ...
        'PaperUnits', 'centimeters', ...
        'PaperSize', [fig_width, fig_height], ...
        'PaperPosition', [0, 0, fig_width, fig_height]);

    % Phase portrait: q_dot versus q, in chronological order.
    % No smoothing, differentiation, or artificial loop closure.
    plot(qi, dqi, line_colors{side}, 'LineWidth', 1.2);

    xlabel('Joint Position (rad)', ...
        'FontName', font_name, 'FontSize', font_label);
    ylabel('Joint Velocity (rad/s)', ...
        'FontName', font_name, 'FontSize', font_label);

    legend(joint_labels{i}, 'Location', 'best', ...
        'FontName', font_name, 'FontSize', font_legend);

    grid on;
    box on;
    set(gca, 'FontName', font_name, 'FontSize', font_axis, ...
        'LineWidth', 0.8);

    if ~isempty(x_limits{i})
        xlim(x_limits{i});
    end
    if ~isempty(y_limits{i})
        ylim(y_limits{i});
    end
end

%% PRINT INFORMATION
fprintf('Loaded: %s\n', csv_file);
fprintf('Selected samples: %d\n', nnz(selected));
fprintf('Time window: %.3f to %.3f s\n', ...
    min(t(selected)), max(t(selected)));
