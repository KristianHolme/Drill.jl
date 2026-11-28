function _record_stat!(cache::RLCache, key::Symbol, value)
    values = get!(cache.stats, key) do
        typeof(value)[]
    end
    push!(values, value)
    return values
end

function _mark_complete!(cache::RLCache)
    if cache.steps_taken >= cache.max_steps && cache.retcode != ReturnCode.Terminated
        cache.retcode = ReturnCode.Success
    end
    return cache
end

step!(cache::RLCache) = train_step!(cache, cache.alg)
