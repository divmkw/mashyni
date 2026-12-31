#include "meshyni/rig.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace meshyni {
namespace {

double clip_time(double time, double duration, bool loop) {
    if (duration == 0) return 0;
    if (!loop) return std::clamp(time, 0.0, duration);
    double t = std::fmod(time, duration);
    if (t < 0) {
        t += duration;
        // A tiny negative remainder may round up to duration. It lies on the
        // last segment, not the first (loop has a half-open [0,D) domain).
        if (t == duration) t = std::nextafter(duration, 0.0);
    }
    return t;
}

// Input layout is validated by the rig layer. For cubic interpolation each
// key occupies three component tuples: incoming tangent, value, outgoing tangent.
void sample_channel(const AnimChannel& ch, double t, Pose& pose) {
    const bool cubic = ch.interpolation == Interpolation::CubicSpline;
    const auto n = ch.components;
    const auto value = [&](std::size_t key) {
        return ch.values.data() + (cubic ? 3 * key + 1 : key) * n;
    };

    const auto after = std::upper_bound(ch.times.begin(), ch.times.end(), t);
    const std::size_t high = static_cast<std::size_t>(after - ch.times.begin());
    const std::size_t low = high == 0 ? 0 : high - 1;
    const bool between = high > 0 && high < ch.times.size() && t != ch.times[low]
                      && ch.interpolation != Interpolation::Step;
    const double* a = value(low);
    const double* b = between ? value(high) : a;
    const double dt = between ? ch.times[high] - ch.times[low] : 0;
    const double u = between ? (t - ch.times[low]) / dt : 0;

    const auto scalar = [&](std::size_t c) -> double {
        if (!between) return a[c];
        if (!cubic) return std::lerp(a[c], b[c], u);
        // glTF tangents are derivatives per second. Convert from seconds to
        // normalized parameter space with this particular segment's duration.
        const long double v = u, w = 1 - v;
        return static_cast<double>(
            (1 + 2*v)*w*w*a[c] + v*w*w*dt*(a + n)[c] +
            v*v*(3 - 2*v)*b[c] - v*v*w*dt*(b - n)[c]);
    };

    auto& local = pose.local[ch.node];
    switch (ch.path) {
        case ChannelPath::Translation:
            local.translation = {scalar(0), scalar(1), scalar(2)};
            break;
        case ChannelPath::Scale:
            local.scale = {scalar(0), scalar(1), scalar(2)};
            break;
        case ChannelPath::Rotation:
            if (between && !cubic) {
                local.rotation = quat_slerp({a[0],a[1],a[2],a[3]}, {b[0],b[1],b[2],b[3]}, u);
            } else {
                // Do not flip quaternion signs for cubic tracks: the authored
                // component tangents belong to these signed key values.
                local.rotation = quat_normalized({scalar(0), scalar(1), scalar(2), scalar(3)});
            }
            break;
        case ChannelPath::Weights:
            for (std::size_t c = 0; c < n; ++c) pose.morph_weights[ch.node][c] = scalar(c);
            break;
    }
}
} // namespace

Pose sample_clip(const AnimatedAsset& asset, std::size_t clip, double seconds, bool loop) {
    if (!std::isfinite(seconds)) throw std::invalid_argument("animation sample time must be finite");
    if (clip >= asset.clips.size()) throw std::out_of_range("animation clip index out of range");
    // rest_pose validates the full asset, including every channel's layout,
    // and supplies the effective default weights for nodes without overrides.
    Pose pose = rest_pose(asset);
    const auto& selected = asset.clips[clip];
    const double t = clip_time(seconds, selected.duration, loop);
    for (const auto& track : selected.channels) sample_channel(track, t, pose);
    validate_pose(asset, pose);
    return pose;
}

} // namespace meshyni
