#include "test_framework.hpp"

#include "cc/rng.hpp"
#include "cc/spatial_hash.hpp"
#include "cc/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

void verify_matches_brute_force(cc::Topology topology, float world_w, float world_h, float cell_size) {
    constexpr uint32_t kCount = 400;
    cc::Rng rng(topology == cc::Topology::Toroidal ? 1111ULL : 2222ULL);

    std::vector<float> xs(kCount);
    std::vector<float> ys(kCount);
    std::vector<float> rs(kCount);

    for (uint32_t i = 0; i < kCount; ++i) {
        xs[i] = rng.uniform_f32(0.0f, world_w);
        ys[i] = rng.uniform_f32(0.0f, world_h);
        // Mix small and large radii (some exceeding cell_size!).
        rs[i] = (i % 17 == 0) ? cell_size * 1.4f : rng.uniform_f32(1.0f, 8.0f);
    }

    cc::SpatialHashGrid grid;
    grid.init(world_w, world_h, cell_size, topology, kCount);
    grid.rebuild(xs.data(), ys.data(), rs.data(), kCount);

    for (int q = 0; q < 80; ++q) {
        const float qx = (q < 10) ? (q % 2 == 0 ? 0.5f : world_w - 0.5f) : rng.uniform_f32(0.0f, world_w);
        const float qy = (q < 10) ? (q % 3 == 0 ? 0.5f : world_h - 0.5f) : rng.uniform_f32(0.0f, world_h);
        const float qr = (q % 5 == 0) ? world_w * 0.6f : rng.uniform_f32(0.0f, 75.0f);
        const bool include_r = (q % 2 == 0);

        std::vector<uint32_t> grid_hits;
        grid.query_circle(qx, qy, qr, xs.data(), ys.data(), rs.data(), include_r,
            [&](uint32_t idx, float, float, float) {
                grid_hits.push_back(idx);
            }
        );

        std::vector<uint32_t> brute_hits;
        for (uint32_t i = 0; i < kCount; ++i) {
            const float dx = cc::shortest_delta(qx, xs[i], world_w, topology);
            const float dy = cc::shortest_delta(qy, ys[i], world_h, topology);
            const float r_sum = qr + (include_r ? rs[i] : 0.0f);
            if (dx * dx + dy * dy <= r_sum * r_sum) {
                brute_hits.push_back(i);
            }
        }

        // Check no duplicate hits from SpatialHashGrid!
        std::sort(grid_hits.begin(), grid_hits.end());
        const auto dup_it = std::adjacent_find(grid_hits.begin(), grid_hits.end());
        CC_CHECK(dup_it == grid_hits.end());

        CC_CHECK_EQ(grid_hits.size(), brute_hits.size());
        if (grid_hits.size() == brute_hits.size()) {
            for (size_t k = 0; k < grid_hits.size(); ++k) {
                CC_CHECK_EQ(grid_hits[k], brute_hits[k]);
            }
        }
    }
}

void test_toroidal_and_bounded_brute_force_equivalence() {
    // Include non-multiple world_size / cell_size to test uniform grid partition.
    verify_matches_brute_force(cc::Topology::Toroidal, 250.0f, 190.0f, 23.0f);
    verify_matches_brute_force(cc::Topology::Bounded, 250.0f, 190.0f, 23.0f);
}

void test_toroidal_corner_wrap_and_huge_radius() {
    constexpr float kW = 100.0f;
    constexpr float kH = 100.0f;
    std::vector<float> xs = {1.0f, 99.0f, 1.0f, 99.0f, 50.0f};
    std::vector<float> ys = {1.0f, 1.0f, 99.0f, 99.0f, 50.0f};
    std::vector<float> rs = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f};

    cc::SpatialHashGrid grid;
    grid.init(kW, kH, 20.0f, cc::Topology::Toroidal, 16);
    grid.rebuild(xs.data(), ys.data(), rs.data(), static_cast<uint32_t>(xs.size()));

    // Query near (0, 0) with radius 5 should hit all 4 corner entities, not center (50, 50).
    std::vector<uint32_t> hits;
    grid.query_circle(0.0f, 0.0f, 5.0f, xs.data(), ys.data(), rs.data(), false,
        [&](uint32_t idx, float, float, float) { hits.push_back(idx); });
    std::sort(hits.begin(), hits.end());
    CC_CHECK_EQ(hits.size(), 4U);
    if (hits.size() == 4U) {
        CC_CHECK_EQ(hits[0], 0U);
        CC_CHECK_EQ(hits[1], 1U);
        CC_CHECK_EQ(hits[2], 2U);
        CC_CHECK_EQ(hits[3], 3U);
    }

    // Absurdly large query radius must return all 5 entities exactly once without UB or duplicates.
    hits.clear();
    grid.query_candidates(50.0f, 50.0f, 1e12f, true, [&](uint32_t idx) { hits.push_back(idx); });
    std::sort(hits.begin(), hits.end());
    CC_CHECK_EQ(hits.size(), 5U);
    CC_CHECK(std::adjacent_find(hits.begin(), hits.end()) == hits.end());
}

void test_empty_and_out_of_bounds_queries() {
    cc::SpatialHashGrid grid;
    grid.init(100.0f, 100.0f, 16.0f, cc::Topology::Bounded, 16);
    grid.rebuild(nullptr, nullptr, nullptr, 0);

    int count = 0;
    grid.query_candidates(50.0f, 50.0f, 20.0f, true, [&](uint32_t) { ++count; });
    CC_CHECK_EQ(count, 0);

    // Single entity near boundary, queried from outside Bounded world.
    float x = 2.0f;
    float y = 2.0f;
    float r = 1.0f;
    grid.rebuild(&x, &y, &r, 1);

    count = 0;
    grid.query_circle(-50.0f, -50.0f, 10.0f, &x, &y, &r, true, [&](uint32_t, float, float, float) { ++count; });
    CC_CHECK_EQ(count, 0);

    count = 0;
    grid.query_circle(-1.0f, 2.0f, 5.0f, &x, &y, &r, true, [&](uint32_t, float, float, float) { ++count; });
    CC_CHECK_EQ(count, 1);
}

void test_ieee754_right_edge_and_nonfinite_queries() {
    // World 100 with cell_size 34 => cols = 3. In float32, (3.0f / 100.0f) rounds UP,
    // so nextafter(100.0f, 0.0f) * float(3/100) == 3.0f; double-precision cell mapping
    // must still find the entity at the exact same right-edge coordinate with radius 0.
    constexpr float kW = 100.0f;
    constexpr float kH = 100.0f;
    const float edge = std::nextafter(kW, 0.0f);
    const float xs[1] = {edge};
    const float ys[1] = {edge};
    const float rs[1] = {0.0f};

    for (cc::Topology topo : {cc::Topology::Toroidal, cc::Topology::Bounded}) {
        cc::SpatialHashGrid grid;
        grid.init(kW, kH, 34.0f, topo, 4);
        CC_CHECK_EQ(grid.cols(), 3);
        grid.rebuild(xs, ys, rs, 1);

        int hits = 0;
        grid.query_circle(edge, edge, 0.0f, xs, ys, rs, false,
            [&](uint32_t idx, float, float, float) {
                CC_CHECK_EQ(idx, 0U);
                ++hits;
            }
        );
        CC_CHECK_EQ(hits, 1);

        // NaN inputs must safely return 0 hits without UB.
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        int nan_hits = 0;
        grid.query_circle(nan, edge, 10.0f, xs, ys, rs, true, [&](uint32_t, float, float, float) { ++nan_hits; });
        grid.query_circle(edge, nan, 10.0f, xs, ys, rs, true, [&](uint32_t, float, float, float) { ++nan_hits; });
        grid.query_circle(edge, edge, nan, xs, ys, rs, true, [&](uint32_t, float, float, float) { ++nan_hits; });
        CC_CHECK_EQ(nan_hits, 0);

        // +Inf query radius must safely visit the single entity once.
        int inf_hits = 0;
        grid.query_candidates(50.0f, 50.0f, inf, true, [&](uint32_t) { ++inf_hits; });
        CC_CHECK_EQ(inf_hits, 1);
    }
}

void test_parallel_rebuild_and_narrow_contacts_large_sparse_grid() {
    constexpr uint32_t kCount = 1200;
    constexpr float kW = 16384.0f;
    constexpr float kH = 16384.0f;
    constexpr float kCell = 16.0f; // 1024x1024 = 1,048,576 cells, mostly empty!
    cc::Rng rng(20261229ULL);

    std::vector<float> xs(kCount);
    std::vector<float> ys(kCount);
    std::vector<float> rs(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
        xs[i] = rng.uniform_f32(0.0f, kW);
        ys[i] = rng.uniform_f32(0.0f, kH);
        rs[i] = (i % 29 == 0) ? 26.0f : rng.uniform_f32(2.0f, 14.0f);
    }

    cc::ThreadPool pool(4);
    cc::SpatialHashGrid g_serial, g_par_det, g_par_fast;
    g_serial.init(kW, kH, kCell, cc::Topology::Toroidal, kCount);
    g_par_det.init(kW, kH, kCell, cc::Topology::Toroidal, kCount);
    g_par_fast.init(kW, kH, kCell, cc::Topology::Toroidal, kCount);

    g_serial.rebuild(xs.data(), ys.data(), rs.data(), kCount, nullptr, true);
    g_par_det.rebuild(xs.data(), ys.data(), rs.data(), kCount, &pool, true);
    g_par_fast.rebuild(xs.data(), ys.data(), rs.data(), kCount, &pool, false);

    CC_CHECK_NEAR(g_par_det.max_entity_radius(), g_serial.max_entity_radius(), 1e-6f);
    CC_CHECK_NEAR(g_par_fast.max_entity_radius(), g_serial.max_entity_radius(), 1e-6f);

    // Deterministic parallel rebuild must emit identical ordered hit lists to serial rebuild!
    for (uint32_t i = 0; i < kCount; i += 7U) {
        std::vector<uint32_t> h_ser, h_det, h_fast, h_brute;
        g_serial.query_narrow_contacts(
            i, xs[i], ys[i], rs[i] + 4.0f, xs.data(), ys.data(), rs.data(),
            [&](uint32_t j, float, float, float) { h_ser.push_back(j); }
        );
        g_par_det.query_narrow_contacts(
            i, xs[i], ys[i], rs[i] + 4.0f, xs.data(), ys.data(), rs.data(),
            [&](uint32_t j, float, float, float) { h_det.push_back(j); }
        );
        g_par_fast.query_narrow_contacts(
            i, xs[i], ys[i], rs[i] + 4.0f, xs.data(), ys.data(), rs.data(),
            [&](uint32_t j, float, float, float) { h_fast.push_back(j); }
        );
        for (uint32_t j = i + 1U; j < kCount; ++j) {
            const float dx = cc::shortest_delta(xs[i], xs[j], kW, cc::Topology::Toroidal);
            const float dy = cc::shortest_delta(ys[i], ys[j], kH, cc::Topology::Toroidal);
            const float lim = rs[i] + rs[j] + 4.0f;
            if (dx * dx + dy * dy <= lim * lim) {
                h_brute.push_back(j);
            }
        }
        CC_CHECK_EQ(h_ser.size(), h_det.size());
        for (size_t k = 0; k < h_ser.size() && k < h_det.size(); ++k) {
            CC_CHECK_EQ(h_ser[k], h_det[k]);
        }
        std::sort(h_ser.begin(), h_ser.end());
        std::sort(h_fast.begin(), h_fast.end());
        CC_CHECK_EQ(h_ser.size(), h_brute.size());
        CC_CHECK_EQ(h_fast.size(), h_brute.size());
        for (size_t k = 0; k < h_brute.size() && k < h_fast.size(); ++k) {
            CC_CHECK_EQ(h_fast[k], h_brute[k]);
        }
    }
}

} // namespace

int main() {
    CC_RUN_TEST(test_toroidal_and_bounded_brute_force_equivalence);
    CC_RUN_TEST(test_toroidal_corner_wrap_and_huge_radius);
    CC_RUN_TEST(test_empty_and_out_of_bounds_queries);
    CC_RUN_TEST(test_ieee754_right_edge_and_nonfinite_queries);
    CC_RUN_TEST(test_parallel_rebuild_and_narrow_contacts_large_sparse_grid);
    return cc_test::summary("test_spatial_hash");
}
