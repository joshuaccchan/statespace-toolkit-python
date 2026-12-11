function fx = cases_uc_specification(matlab_repo)
% cases_uc_specification - the helpers of tutorials/uc_specification on quarterly US CPI
% inflation and the SPF 10-year CPI expectation: uc_options; ar_model, ma1_psi, ckp_run,
% cck_sampler and fc_origin (each model) on the replay stream, with short chains; ckp_forecast
% and cck_forecast on the replay stream, from short chains run with the built-in random
% numbers; and sim_uc, sim_ckp, sim_cck and sim_ar, local functions of build.m, on the replay
% stream. The helpers are private to the tutorial, so they run from copies in a temporary
% folder; the local functions are cut from build.m into files of their own. ckp_run and
% fc_origin take the path of the toolkit first, which the cases leave out of their inputs.
tut = fullfile(matlab_repo, 'tutorials', 'uc_specification');
tmp = tempname;
mkdir(tmp);
cleanup = onCleanup(@() remove_folder(tmp));
copyfile(fullfile(tut, 'private', '*.m'), tmp);
src = fileread(fullfile(tut, 'build.m'));
heads = {'function s = sim_uc(out)', 'function s = sim_ckp(r, yT)', ...
    'function s = sim_cck(out, piT)', 'function s = sim_ar(f, y)'};
for k = 1:numel(heads)
    i = strfind(src, heads{k});
    assert(isscalar(i), 'build.m has no line %s', heads{k});
    j = regexp(src(i+1:end), '\nfunction ', 'once');
    if isempty(j), j = numel(src) - i + 1; end
    fid = fopen(fullfile(tmp, [regexp(heads{k}, 'sim_\w+', 'match', 'once') '.m']), 'w');
    fwrite(fid, src(i:i+j-1));
    fclose(fid);
end
addpath(tmp);
ckp = @(y, nloop, burnin, thin, seed) ckp_run(matlab_repo, y, nloop, burnin, thin, seed);
fco = @(y, z, t, name, fc, sd) fc_origin(matlab_repo, y, z, t, name, fc, sd);

data = readtable(fullfile(matlab_repo, 'examples', 'data', 'USCPI_quarterly.csv'));
y = data.inflation;  T = numel(y);
spf = readtable(fullfile(matlab_repo, 'examples', 'data', 'USCPI10_SPF.csv'));
z = nan(T, 1);
[~, ia, ib] = intersect(data.observation_date, spf.observation_date);
z(ia) = spf.CPI10(ib);
i0 = find(~isnan(z), 1);

    % the options of each model of ssm.models.uc, as one string of names and values
names = {'UC', 'UC-MA', 'UCSV', 'ARbound', 'CCK', 'AR4', 'UC-SVgap'};
isuc = [1 2 3 7];
opts = @(name) strjoin(cellfun(@as_text, uc_options(name), 'UniformOutput', false), ',');
fx.uc_options = cellfun(@(s) run_case(opts, {s}, 1), names(isuc), 'UniformOutput', false);

    % the AR(p) benchmark: p = 4, 2 and 1
fx.ar_model = {replay_case(501, @ar_model, {y(1:80), 4, 5, 3}, 1), ...
    replay_case(502, @ar_model, {y(100:160), 2, 4, 2}, 1), ...
    replay_case(503, @ar_model, {y(200:250), 1, 3, 2}, 1)};

    % the MA(1) coefficient: a moderate MA term, from psi = 0 and from inside the interval,
    % with constant and with time-varying precisions; an MA term near the bound
rng(16, 'twister');
n = 120;
u = randn(n + 1, 1);
xm = u(2:end) + .4*u(1:end-1);
iv = exp(-.5*sin((1:n)'/9));
xb = u(2:end) + .97*u(1:end-1);
fx.ma1_psi = {replay_case(511, @ma1_psi, {0, xm, ones(n, 1), .25^2, .99}, 2), ...
    replay_case(512, @ma1_psi, {.3, xm.*sqrt(1./iv), iv, .25^2, .99}, 2), ...
    replay_case(513, @ma1_psi, {-.2, xm, 2*ones(n, 1), 1, .99}, 2), ...
    replay_case(514, @ma1_psi, {.9, xb, ones(n, 1), 1, .99}, 2)};

    % the bounded trend model: short runs, every draw of the paths kept, every second, none
fx.ckp_run = {replay_case(521, ckp, {y(161:240), 5, 2, 1, 1}, 1), ...
    replay_case(522, ckp, {y(1:60), 6, 2, 2, 1}, 1), ...
    replay_case(523, ckp, {y(240:T), 4, 2, Inf, 1}, 1)};

    % M1 of Chan, Clark and Koop (2018): the first 40 quarters after the first SPF quarter, and
    % the last 60
fx.cck_sampler = {replay_case(541, @cck_sampler, {y(i0+1:i0+40), y(i0), z(i0+1:i0+40), 4, 3}, 1), ...
    replay_case(542, @cck_sampler, {y(T-59:T), y(T-60), z(T-59:T), 3, 4}, 1)};

    % the forecasts of the two samplers, from short chains
rng(17, 'twister');
rk = ckp_run(matlab_repo, y(161:240), 30, 10, Inf, 17);
fx.ckp_forecast = {replay_case(531, @ckp_forecast, {rk, y(240)}, 1)};
rng(18, 'twister');
oc = cck_sampler(y(i0+1:i0+60), y(i0), z(i0+1:i0+60), 20, 10);
fx.cck_forecast = {replay_case(551, @cck_forecast, {oc, y(i0+60)}, 1)};

    % the forecasts of every model from 2005Q2, with short chains; AR(4) and UC from the end of
    % the sample, where neither target is observed, and CCK two quarters before it, where the
    % next quarter is
fc = struct('nsim', 4, 'burnin', 3);
fx.fc_origin = {};
for k = 1:numel(names)
    fx.fc_origin{end+1} = replay_case(560 + k, fco, {y, z, 230, names{k}, fc, 1}, 1);
end
fx.fc_origin{end+1} = replay_case(568, fco, {y, z, T, 'AR4', fc, 1}, 1);
fx.fc_origin{end+1} = replay_case(569, fco, {y, z, T, 'UC', fc, 1}, 1);
fx.fc_origin{end+1} = replay_case(570, fco, {y, z, T - 2, 'CCK', fc, 1}, 1);

    % y_{T+1} and the four-quarter average simulated forward from short chains: each model of
    % ssm.models.uc, the bounded trend model, M1 and the AR(4)
rng(19, 'twister');
fx.sim_uc = {};
for k = isuc
    o = uc_options(names{k});
    res = ssm.models.uc(y(200:260), o{:}, 'nsim', 6, 'burnin', 2, 'horizon', 0);
    fx.sim_uc{end+1} = replay_case(580 + k, @sim_uc, {res}, 1);
end
fx.sim_ckp = {replay_case(591, @sim_ckp, {rk, y(240)}, 1)};
fx.sim_cck = {replay_case(592, @sim_cck, {oc, y(i0+60)}, 1)};
f6 = ar_model(y(1:100), 4, 6, 2);
fx.sim_ar = {replay_case(593, @sim_ar, {f6, y(1:100)}, 1)};
end

function s = as_text(v)
% an option name or value as text
if ischar(v), s = v; else, s = mat2str(v); end
end

function remove_folder(tmp)
rmpath(tmp);
rmdir(tmp, 's');
end
