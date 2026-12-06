"""
This will generate the parity mapping for dNAM with 8x10 origami. 
The file takes parity number and parity coverage as an argument.
Finally, the parity mapping is written in a text file.
"""
import random
from collections import defaultdict
import argparse
import numpy as np
import origami_design as od
from datetime import datetime
import os

# Origami Dimensions
ROW = 8
COLUMN = 10

def read_n_parse_args():
    """
    Read argument from command line
    :return: arguments
    """
    parser = argparse.ArgumentParser(description="create parity mapping based on the number of parity bits.")
    parser.add_argument("-pn", "--parity_number", help="Number of parity for encoding", default=24)
    parser.add_argument("-pc", "--parity_coverage", help="Number of positions required for each parity", default=8)
    parser.add_argument("-mo", "--max_overlap", type=int, default=2,
                        help="Max parity bits any two data cells may share (default: 2). "
                             "Lower values reduce cancellation when multiple errors occur.")
    args = parser.parse_args()
    return args

def mirror(point, axis):
    x, y = point
    if axis == 'x':
        return (x, COLUMN - 1 - y)
    elif axis == 'y':
        return (ROW - 1 - x, y)
    elif axis == 'xy':
        return (ROW - 1 - x, COLUMN - 1 - y)
    return point

def find_mirrors(parity_position: tuple):
    mirrors = []
    for a in ['x', 'y', 'xy']:
        mirrored_point = mirror(parity_position, a)
        mirrors.append(mirrored_point)
    return mirrors

def define_parity_positions(number_of_parity: int):
    if number_of_parity == 24:
        positions = od.parity_mapping_24()
    elif number_of_parity == 16:
        positions = od.parity_mapping_16()
    elif number_of_parity == 40:
        positions = od.parity_mapping_40()
    
    return positions

def find_unique_positions(parity_positions):
    new_positions = parity_positions
    for parity_index in new_positions:
        mirrors = find_mirrors(parity_index)
        for mirror in mirrors:
            new_positions.remove(mirror)
    return new_positions

def create_matrix():
    all_positions = []
    for i in range(ROW):
        for j in range(COLUMN):
            all_positions.append((i, j))
    return all_positions

def get_except_parity(all_positions, args):
    parity_pos = define_parity_positions(int(args.parity_number))
    for pos in parity_pos:
        all_positions.remove(pos)
    
    return all_positions

# Helper function to check if a point or its mirrors are in selected set
def is_valid(point, selected):
    mirrors = [
        mirror(point, 'x'),
        mirror(point, 'y'),
        mirror(point, 'xy')
    ]
    return all(m not in selected for m in mirrors)


def _max_pairwise_overlap(full_mapping):
    """
    Compute the maximum parity-bit overlap between any two data cells
    in the COMPLETE (mirrored) mapping.

    Returns the maximum shared-parity count across all cell pairs.
    """
    orientation_cells = {(1, 0), (1, 9), (6, 0), (6, 9)}
    # Build cell → covering-parity-bits reverse map
    cell_to_parities = defaultdict(set)
    for parity, cells in full_mapping.items():
        for cell in cells:
            if cell not in orientation_cells:
                cell_to_parities[cell].add(parity)

    data_cells = list(cell_to_parities.keys())
    max_shared = 0
    for i, a in enumerate(data_cells):
        for b in data_cells[i + 1:]:
            shared = len(cell_to_parities[a] & cell_to_parities[b])
            if shared > max_shared:
                max_shared = shared
    return max_shared


# Now pick non-mirrored points for each parity position
def generate_seeds_4_unique(unique_parity_positions, all_except_parity,
                            parity_coverage, max_overlap=2):
    """
    Assign `parity_coverage` data cells to each unique parity position.
    max_overlap is passed through for the caller but is not enforced here;
    enforcement happens after mirroring via generate_with_overlap_constraint.
    """
    parity_to_positions = {}

    for parity in unique_parity_positions:
        available = all_except_parity.copy()
        selected = set()

        while len(selected) < parity_coverage and available:
            point = random.choice(available)
            if is_valid(point, selected):
                selected.add(point)
                # Also remove its mirrors from availability to avoid picking them
                mirrors = [
                    mirror(point, 'x'),
                    mirror(point, 'y'),
                    mirror(point, 'xy')
                ]
                for m in mirrors:
                    if m in available:
                        available.remove(m)
                if point in available:
                    available.remove(point)
            else:
                available.remove(point)

        parity_to_positions[parity] = list(selected)
    return parity_to_positions

def generate_mirrors_across_axis(seed_of_unique_positions, axis):
    all_positions = seed_of_unique_positions
    new_set = {}
    for pos, values in all_positions.items():
        mirrors = []
        pos_mirror = mirror(pos, axis)
        for _, (x, y) in enumerate(values):
            mirrors.append(mirror((x, y), axis))
        new_set[pos_mirror] = mirrors
    return new_set

def generate_all(seed_of_unique_positions):
    x_mirrors = generate_mirrors_across_axis(seed_of_unique_positions, "x")
    y_mirrors = generate_mirrors_across_axis(seed_of_unique_positions, "y")
    xy_mirrors = generate_mirrors_across_axis(seed_of_unique_positions, "xy")

    copy_of_unique_positions = seed_of_unique_positions.copy()
    copy_of_unique_positions.update(x_mirrors)
    copy_of_unique_positions.update(y_mirrors)
    copy_of_unique_positions.update(xy_mirrors)
    return copy_of_unique_positions


def generate_with_overlap_constraint(unique_parity_positions, all_except_parity,
                                     parity_coverage, max_overlap=2, max_retries=5000):
    """
    Repeatedly generate a full (mirrored) parity mapping until the actual
    pairwise overlap between every pair of data cells is <= max_overlap.

    The overlap check is done on the COMPLETE mapping (after mirroring) so
    that cancellation introduced by mirror-symmetric assignments is caught.

    Raises RuntimeError if no valid mapping is found within max_retries.
    """
    for attempt in range(1, max_retries + 1):
        seeds = generate_seeds_4_unique(unique_parity_positions, all_except_parity,
                                        parity_coverage)
        full = generate_all(seeds)
        actual_max = _max_pairwise_overlap(full)
        if actual_max <= max_overlap:
            print(f"Valid mapping found after {attempt} attempt(s)  "
                  f"(max_pairwise_overlap={actual_max})")
            return full
    raise RuntimeError(
        f"Could not find a mapping with max_overlap={max_overlap} "
        f"in {max_retries} retries. Try relaxing the constraint."
    )


def create_file_name(parity_number):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"parity_mapping_{parity_number}_{timestamp}.txt"
    return file_name

def write_in_txt(data, file_name):
    # Write the formatted dictionary content to the file
    with open(file_name, "w") as file:
        file.write("{\n")
        for key, values in data.items():
            file.write(f"\t{key}:")
            file.write(f" {values},\n")
            file.write("\n")
        file.write("}\n")

def main():
    args = read_n_parse_args()
    parity_positions = define_parity_positions(int(args.parity_number))
    copy_parity_positions = parity_positions.copy()
    unique_parity_positions = find_unique_positions(copy_parity_positions)
    print("unique parity positions", unique_parity_positions)
    all_positions = create_matrix()
    print("all_positions", all_positions)
    data_index_orientation_checksum_positions = get_except_parity(all_positions, args)
    print("data_index_orientation_checksum_positions", len(data_index_orientation_checksum_positions))
    complete_parity_mapping = generate_with_overlap_constraint(
        unique_parity_positions,
        data_index_orientation_checksum_positions,
        int(args.parity_coverage),
        max_overlap=args.max_overlap,
    )
    print("complete_parity_mapping", complete_parity_mapping)
    file_name = create_file_name(int(args.parity_number))
    write_in_txt(complete_parity_mapping, file_name)


if __name__ == '__main__':
    main()
