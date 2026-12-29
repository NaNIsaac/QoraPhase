function starts_driver(param_file, data_file, out_dir, seeds)
% Saves the starting objects of measured_driver.m's runs, one start-<seed>.mat per seed: the same
% rng(seed) and the same call, without the iterations. For benchmarks/speed.py.
saved = load(param_file).params;
data = sqrt(abs(double(load(data_file).array)));
ss = round(saved.size_init([2, 1, 3]));
for seed = seeds
    rng(seed);
    [pn, support] = make_intial_support(data, ss, saved);
    start = single(gather(pn));
    support = logical(gather(support));
    save(fullfile(out_dir, sprintf('start-%d.mat', seed)), 'start', 'support', '-v7');
end
end
