# What can a camera see before a blind turn?

[Learning map](../learn/index.md) · Prerequisite: [Observations and actions](fundamentals.md)

A driver starts turning left before the exit comes into view. Could a student
learn that move from a single image? First ask what told the driver to turn.
A teacher with a route preview can see a reason to steer that is missing from
its student's picture. Even a perfect copy of every visible wall would leave
that gap.

## Three views of the same bend

The **state** observation gives the policy 82 numbers. They include forward
and lateral speed, 11 road rays and the next five route gates relative to the
kart. A gate can describe the course beyond a wall. The teacher has privileged
information, even though it doesn't know everything about the simulation.

**Sensor RGB** draws a diagram from those 11 rays. Each spoke shows a distance
and its tip indicates whether the sensor flagged a drop. A black gap between
spokes means nobody measured that direction. Enlarging the diagram won't
reveal a narrow obstacle between rays.

**Camera RGB** casts a separate ray through each pixel of a synthetic pinhole
camera behind the kart. The nearest collision surface determines what appears:
shaded walls can hide the exit, and a patterned floor gives motion cues across
frames. There is no route overlay, speedometer or visible kart model. This is
not a screenshot of the textured game client.

## Why a wall grows as you approach

In the [OpenCV pinhole model](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html),
horizontal offset from the image centre is `focal length × sideways distance / depth`,
using camera coordinates. The default 96-pixel width and 90-degree horizontal
field of view give a focal length of 48 pixels. As an illustration, a visible
wall edge 2 m to the right at 12 m depth projects `48 × 2 / 12 = 8` pixels
right of centre. At 6 m depth the offset doubles. A single offset of 8 pixels
also fits 1 m right at 6 m depth. Position in the image alone doesn't tell
you how soon you'll hit the wall.

## Exercise: which frame gets the label?

On paper, mark three frames at 0, 32 and 64 ms. Suppose the kart goes straight
at 0 ms, starts steering left at 32 ms and the race ends at 64 ms. Which frame
should a student use to predict that first left command?

Use **32 ms**, paired with the teacher's prediction before applying the input.
The 64 ms frame already shows its consequences. Using it would teach the model
with information unavailable at decision time. The terminal frame has no next
command. See the [camera timing checks](../vision.md) for how to verify the clock.

## Does a speedometer help?

The [matched camera experiment](../research/vision-followup.md) added one signed,
normalised forward-speed reading per frame to a four-frame student. At 48 × 27,
clean terminal progress rose from 123.080 to 359.756 m; at 96 × 54 the difference
was under a metre. Neither variant finished. This one-epoch, one-seed check
can't establish a reliable speed advantage. It does illustrate why the hybrid
must be scored separately: it receives speed directly.

[Chen et al., *Learning by Cheating*](https://arxiv.org/abs/1912.12294) explore
privileged teachers for visual driving. To keep the student camera-only, try
[inferring motion from frame history](memory.md), then examine what happens
when [the student chooses its own route through the bend](dagger.md).

**Case study:** [Can an image-only policy still memorise the demonstration?](../research/camera-finish.md)

[Compare the model families](../models.md) and separate pixels rendered for a driver from a HUD drawn for a spectator.
