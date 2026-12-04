/*
  This file is part of MADNESS.

  Copyright (C) 2007,2010 Oak Ridge National Laboratory

  This program is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program; if not, write to the Free Software
  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307 USA

  For more information please contact:

  Robert J. Harrison
  Oak Ridge National Laboratory
  One Bethel Valley Road
  P.O. Box 2008, MS-6367

  email: harrisonrj@ornl.gov
  tel:   865-241-3937
  fax:   865-572-0680
*/

/// \file device/sup_bound.cc
/// \brief Bounds on the largest magnitude of device functions per box (cf. madness/mra/supbound.h),
/// for the destination screen of the device exchange (cf. madness/mra/applyscreen.h).

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include "common.h"

namespace madness {

namespace {

/// the bounds of one group's functions at one box, as gathered from the processes
struct SupBoundEntry {
    long offset = 0;              // the group's first function in the set
    Key<3> key;
    std::vector<double> bounds;   // negative: the box is below the function's leaf

    template <typename Archive>
    void serialize(Archive& ar) {
        ar & offset & key & bounds;
    }
};

} // namespace

void DeviceSupBounds::bounds(const Key<3>& key, double* out) const {
    for (const Group& g : groups_) {
        double* o = out + g.offset;
        std::fill(o, o + g.size, -1.0);
        std::size_t remaining = g.size;
        // from the box up: a function's bound is the first one held on the way, its own or (for a box
        // below the function's leaf) the leaf's
        for (Key<3> k = key;; k = k.parent()) {
            const auto it = g.box.find(k);
            if (it != g.box.end()) {
                const std::vector<double>& b = it->second;
                for (std::size_t j = 0; j < g.size; ++j) {
                    if (o[j] < 0.0 && b[j] >= 0.0) {
                        o[j] = b[j];
                        --remaining;
                    }
                }
            }
            if (remaining == 0 || k.level() == 0) break;
        }
        if (remaining > 0) {
            for (std::size_t j = 0; j < g.size; ++j)
                if (o[j] < 0.0) o[j] = unbounded();
        }
    }
}

std::size_t DeviceSupBounds::num_boxes() const {
    std::size_t n = 0;
    for (const Group& g : groups_) n += g.box.size();
    return n;
}

DeviceSupBounds device_sup_bounds(World& world, DeviceFunctions& f) {
    const DeviceLayout layout = layout_of(f);
    auto fns = make_mrattg_functionset(layout);
    MraGraph g;
    g.name = "sup_bounds";
    NodeEdge in_e;
    RecEdge rec_e;
    ttg::Edge<mra::Key<3>, std::vector<double>> tree_e("sup_bounds-tree");
    // [ttg: reconstruct + sup bound per leaf, max up the tree]
    g.add(device_ops::make_feed(f, g.control, in_e, true /* keep */, "sup_bounds_feed", layout));
    g.add(mra::make_reconstruct(fns, g.K, false, g.functiondata, in_e, rec_e, "sup_bounds_reconstruct",
                                device_procmap(layout), device_devicemap(layout)));
    for (auto& op : mra::make_sup_bound_tree<double, 3>(fns, rec_e, tree_e, FunctionDefaults<3>::get_cell_volume(),
                                                         "sup_bounds", device_procmap(layout),
                                                         device_devicemap(layout))) {
        g.add(std::move(op));
    }
    std::mutex mutex;
    std::vector<SupBoundEntry> local;
    auto sink = ttg::make_tt(
        [&](const mra::Key<3>& key, std::vector<double>&& b) {
            if (b.empty()) return;   // undefined for every function: nothing to hold
            SupBoundEntry e{long(fns->global_offset(key)), key.to_madness_key(), std::move(b)};
            std::lock_guard<std::mutex> lock(mutex);
            local.push_back(std::move(e));
        },
        ttg::edges(tree_e), ttg::edges(), "sup_bounds_sink", {"tree"}, {});
    sink->set_keymap(device_procmap(layout));
    g.add(std::move(sink));
    g.execute();

    // one value per box and function: small next to the functions, so every process holds all of them
    std::vector<SupBoundEntry> all = world.gop.concat0(local, 64 * 1024 * 1024);   // sent in batches of this size
    world.gop.broadcast_serializable(all, 0);

    DeviceSupBounds result;
    std::map<long, std::size_t> group_of;   // by the offset of the group's first function
    for (mra::FunctionGroup b = 0; b < layout->num_groups(); ++b) {
        DeviceSupBounds::Group grp;
        grp.offset = layout->offset(b);
        grp.size = layout->group_size(b);
        group_of[long(grp.offset)] = result.groups_.size();
        result.nfunctions_ = std::max(result.nfunctions_, grp.offset + grp.size);
        result.groups_.push_back(std::move(grp));
    }
    for (SupBoundEntry& e : all) {
        const auto it = group_of.find(e.offset);
        MADNESS_CHECK_THROW(it != group_of.end(), "device_sup_bounds: a box of an unknown group");
        DeviceSupBounds::Group& grp = result.groups_[it->second];
        MADNESS_CHECK_THROW(e.bounds.size() == grp.size, "device_sup_bounds: bounds of the wrong size");
        grp.box.emplace(e.key, std::move(e.bounds));
    }
    return result;
}

} // namespace madness
