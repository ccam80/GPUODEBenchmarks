# Peak times of a sampled signal, as peaks.py finds them; include protocol.jl first.

"Return the first PEAK_SLOTS peak times in seconds of a signal sampled at TRACE_EVERY_S, 2 TRACE_EVERY_S and so on, then zeros; every slot is NaN when a sample is not finite."
function peak_times(signal)
    all(isfinite, signal) || return fill(NaN, PEAK_SLOTS)
    times = zeros(Float64, PEAK_SLOTS)
    slot = 0
    for i in 2:(length(signal) - 1)
        left, middle, right = Float64(signal[i - 1]), Float64(signal[i]), Float64(signal[i + 1])
        middle > left && middle >= right && middle > PEAK_THRESHOLD || continue
        slot += 1
        times[slot] = (i + 0.5 * (left - right) / (left - 2.0 * middle + right)) * TRACE_EVERY_S
        slot == PEAK_SLOTS && break
    end
    return times
end
