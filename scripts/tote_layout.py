"""Canonical upright tote layout and containment in each tote's own frame."""
import numpy as np
TABLE_TOP = .777875
# Robot faces +X: left is +Y, right is -Y.
TOTE_GAP = 0.0
PAIR_OFFSET_Y = -.14  # provisional: best pregrasp count in matched offset sweep; 0/100 full successes
TOTE_CENTERS = {'blue': (.45, PAIR_OFFSET_Y+(.6096+TOTE_GAP)/2, TABLE_TOP),
                'gray': (.45, PAIR_OFFSET_Y-(.6096+TOTE_GAP)/2, TABLE_TOP)}
TOTE_QUAT = (2**-.5, 0., 0., 2**-.5)  # 90 degrees about world Z
INNER_HALF = np.array([.5461/2, .3302/2])
OUTER_HALF = np.array([.6096/2, .381/2])
BASE_THICKNESS = .015875
HEIGHT = .127

def source_xy_bounds(margin=0.):
    center=np.array(TOTE_CENTERS['blue'][:2])
    half=INNER_HALF[::-1]  # long axis is world Y after rotation
    low=center-half+margin
    high=center+half-margin
    high[1]=center[1]-margin  # robot-relative right half: negative world Y
    return low,high

def destination_xy_bounds(margin=0.):
    """Left half of gray in robot coordinates: toward the gap and blue tote."""
    center=np.array(TOTE_CENTERS['gray'][:2])
    half=INNER_HALF[::-1]
    low=center-half+margin
    high=center+half-margin
    low[1]=center[1]+margin
    return low,high

def sample_reference_xy(relative_vertices, rng, destination=False, margin=.008):
    """Sample a reference point while keeping every vertex within its half-tote.

    Lower X is nearer the robot. Source samples favor lower Y, destination
    samples higher Y, bringing both ends of the transfer toward the central gap.
    Vertices may be relative to the object origin OR the actual grasp site.
    """
    v=np.asarray(relative_vertices)
    low,high=(destination_xy_bounds(margin) if destination else source_xy_bounds(margin))
    low=low-v[:,:2].min(0);high=high-v[:,:2].max(0)
    if np.any(high<low):
        raise ValueError('Tool does not fit the requested half-tote at this orientation')
    fraction=rng.beta(1.5,4.,size=2)
    if destination:fraction[1]=1.-fraction[1]
    return low+fraction*(high-low)

def contains(vertices, model, data, color, right_half=False, check_height=False, left_half=False):
    bid=model.body(color+'_tote').id
    pos=data.xpos[bid];rotation=data.xmat[bid].reshape(3,3)
    local=(np.asarray(vertices)-pos)@rotation
    valid=np.all(local[:,:2]>-INNER_HALF) and np.all(local[:,:2]<INNER_HALF)
    if right_half:valid=valid and np.all(np.asarray(vertices)[:,1]<pos[1])
    if left_half:valid=valid and np.all(np.asarray(vertices)[:,1]>pos[1])
    if check_height:valid=valid and local[:,2].min()>BASE_THICKNESS-.0025 and local[:,2].max()<HEIGHT
    return bool(valid)
