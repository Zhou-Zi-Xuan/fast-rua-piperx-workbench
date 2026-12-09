"""The single-arm PiperX API exposed to Fast-RUA's Python worker."""

# Preload the reply types before the worker restricts filesystem access.
from ...benches import results as _arm_results
from ...robot import results as _vision_results


class Robot:
    """One fixed PiperX arm, one AGX gripper, a fixed RGB-D camera and a wrist RGB camera."""

    def __init__(self, call):
        self._call = call

    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, speed=None, dry_run=False):
        """Move the fingertip center in base coordinates (metres, degrees). A dry run checks the path.
        A move preserves the gripper opening. Use robot.gripper(opening) separately.
        Pitch 90 points down. The host caps translation at 0.020 m/s. Returns a Move.
        """
        return self._call("goto", (xyz,), dict(by=by, pitch=pitch, yaw=yaw, roll=roll,
                                               speed=speed, dry_run=dry_run))

    def recheck_grasp(self, spot):
        """Remeasure the selected blue cube from two fixed RGB-D frames with the arm stationary.
        Returns a fresh Spot with .grasp, or ends the attempt if depth remains unreliable.
        """
        return self._call("recheck_grasp", (spot,), {})

    def plan_transfer(self, xyz):
        """Preflight carrying a grasped object to a hover XYZ. Checks the original orientation
        and, for a near-vertical tool with failed IK, small outward tilts at the same XYZ.
        Returns a dry-run Move. Use its .target and .target_angles in a separate goto.
        """
        return self._call("plan_transfer", (xyz,), {})

    def gripper(self, opening, *, grasp_surface=None):
        """Open/close or set a fraction of 80 mm. For a top-down pickup pass the measured top Spot
        to gripper('close', grasp_surface=spot). The host checks fingertip height and grasp feedback.
        """
        kwargs = {} if grasp_surface is None else {"grasp_surface": grasp_surface}
        return self._call("gripper", (opening,), kwargs)

    def home(self):
        """Return the fingertip to the session's initial pose, keeping the opening. Returns a Move."""
        return self._call("home", (), {})

    def wait(self, n):
        """Wait n ticks at 15 Hz, from 0 to 150 ticks."""
        return self._call("wait", (n,), {})

    @property
    def task(self):
        """TaskInfo with the instruction, starting pose and action budget."""
        return self._call("task", (), {})

    def state(self):
        """Read fingertip position .at, .angles, measured .width_m and estimated .holding."""
        return self._call("state", (), {})

    def image(self, cam):
        """Capture an RGB array (480, 640, 3) from 'over_shoulder' or 'wrist'."""
        return self._call("image", (cam,), {})

    def depth(self, cam):
        """Read aligned metric depth (480, 640) for the latest 'over_shoulder' observation."""
        return self._call("depth", (cam,), {})

    def look(self, cams="all", *, grid=False, marks=None, crop=None, zoom=None, note=None):
        """Attach fresh images from 'over_shoulder', 'wrist', a list, or 'all'.
        Grid labels and (x,y) marks use full-frame pixels. Crop first, then zoom for viewing.
        """
        return self._call("look", (cams,), dict(grid=grid, marks=marks, crop=crop, zoom=zoom, note=note))

    def camera(self, cam):
        """Read fixed camera calibration or wrist RGB metadata."""
        return self._call("camera", (cam,), {})

    def to_world(self, cam, xy, *, z=None):
        """Project an original 'over_shoulder' pixel to a Spot in the arm base frame.
        Default uses aligned measured depth. For an independently known plane, z is its height in metres.
        For the visible tabletop blue cube, spot.grasp contains centered goto arguments.
        Use the same XY and angles at hover, then descend with robot.goto(**spot.grasp).
        """
        return self._call("to_world", (cam, xy), dict(z=z))

    def to_pixel(self, xyz, cam):
        """Project a base-frame point into 'over_shoulder' pixels. Returns None outside the image."""
        return self._call("to_pixel", (xyz, cam), {})

    def __repr__(self):
        return "PiperX single arm: goto, plan_transfer, recheck_grasp, gripper, home, wait | task, state, image, depth, look, camera, to_world, to_pixel"
