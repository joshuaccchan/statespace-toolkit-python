function fx = cases_sv_volatility(matlab_repo)
% cases_sv_volatility - the helpers of tutorials/sv_volatility on the last 300 returns of the
% dollar-euro rate: ewma, sv_options, fc_origin (the stochastic volatility models on the replay
% stream, with short chains) and sim_next, a local function of build.m, on the replay stream.
% The helpers are private to the tutorial, so they run from copies in a temporary folder;
% sim_next is cut from build.m into a file of its own.
tut = fullfile(matlab_repo, 'tutorials', 'sv_volatility');
tmp = tempname;
mkdir(tmp);
cleanup = onCleanup(@() remove_folder(tmp));
copyfile(fullfile(tut, 'private', '*.m'), tmp);
src = fileread(fullfile(tut, 'build.m'));
i = strfind(src, 'function y1 = sim_next(res)');
assert(isscalar(i), 'build.m has no function sim_next');
j = regexp(src(i+1:end), '\nfunction ', 'once');
if isempty(j), j = numel(src) - i + 1; end
fid = fopen(fullfile(tmp, 'sim_next.m'), 'w');
fwrite(fid, src(i:i+j-1));
fclose(fid);
addpath(tmp);

data = readtable(fullfile(matlab_repo, 'examples', 'data', 'USDEUR_daily.csv'));
p = data.USD_EUR(~isnan(data.USD_EUR));
y = 100*diff(log(p));
y = y(end-299:end);

    % the EWMA variance, at the default decay factor and another, from the whole window and
    % from its first 37 returns
fx.ewma = {run_case(@ewma, {y, .94}, 1), run_case(@ewma, {y(1:37), .9}, 1)};

    % the options of each model, as one string of names and values
names = {'SV', 'SV-t', 'SV-RW', 'SV-RW-t', 'SV-MA'};
opts = @(name) strjoin(sv_options(name), ',');
fx.sv_options = cellfun(@(s) run_case(opts, {s}, 1), names, 'UniformOutput', false);

    % the forecasts: the EWMA with every return and with the last 100, from inside the sample
    % and from its end; each stochastic volatility model with every return, and SV-t and
    % SV-RW with the last 150 from the end of the sample
fc = struct('nsim', 20, 'burnin', 10);
fx.fc_origin = {run_case(@fc_origin, {y, 250, Inf, 'EWMA', fc, 1}, 1), ...
    run_case(@fc_origin, {y, 300, 100, 'EWMA', fc, 1}, 1)};
for k = 1:numel(names)
    fx.fc_origin{end+1} = replay_case(400 + k, @fc_origin, {y, 250, Inf, names{k}, fc, 1}, 1);
end
fx.fc_origin{end+1} = replay_case(406, @fc_origin, {y, 300, 150, 'SV-t', fc, 1}, 1);
fx.fc_origin{end+1} = replay_case(407, @fc_origin, {y, 300, 150, 'SV-RW', fc, 1}, 1);

    % y_{T+1} simulated forward from short chains: AR(1) and normal, random walk and
    % Student-t, MA(1), and ARMA(1,1) with Student-t errors and no mean
rng(15, 'twister');
spec = {{}, {'vol', 'rw', 'dist', 't'}, {'errors', 'ma'}, ...
    {'errors', 'arma', 'dist', 't', 'mean', false}};
fx.sim_next = {};
for k = 1:numel(spec)
    res = ssm.models.sv(y, spec{k}{:}, 'nsim', 6, 'burnin', 2);
    fx.sim_next{end+1} = replay_case(410 + k, @sim_next, {res}, 1);
end
end

function remove_folder(tmp)
rmpath(tmp);
rmdir(tmp, 's');
end
