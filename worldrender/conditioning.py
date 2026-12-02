# Adapted from SolarRenderer (Apache-2.0) for WorldRender inference.
import re

WHITEBOX = (
    "an untextured grey rendering of the scene and the main character, from the same camera "
    "as the target video, giving the layout of the scene, the character's pose and motion, and the "
    "camera of every frame",
    "(frame-by-frame layout, character pose and motion, camera): attribute_transfer - the layout, the "
    "character's pose and motion and the camera are followed; materials, colours, lighting and any "
    "added detail are the target video's own; the grey look of {v} is not shown",
)


def reference_prompt(caption, first, memories):
    what, kept = WHITEBOX
    lines = [f"<Video 1> is {what}."]
    keep = [f"<Video 1> {kept.format(v='<Video 1>')}."]
    tasks = "reference generation"
    head = "The target video follows the frame-by-frame structure and motion of <Video 1>. "
    detail = caption.strip()
    if first:
        lines.append("<Video 2> is the first frame of [Shot 1], held still.")
        keep.append(
            "<Video 2> ([Shot 1] first frame): fully_preserved - the composition, subjects, "
            "materials, colours and lighting of <Video 2> are the target video's first frame."
        )
        tasks = "keyframe completion + reference generation"
        head = (
            "The target video begins from <Video 2> and follows the frame-by-frame "
            "structure and motion of <Video 1>. "
        )
        opening = "[Shot 1] The shot begins from <Video 2>. "
        detail = (
            re.sub(r"\[Shot 1\]\s*", opening, detail, count=1)
            if "[Shot 1]" in detail
            else opening + detail
        )
    for index, spans in enumerate(memories.values(), 1):
        picture = f"<Picture {index}>"
        times = ", ".join(f"{timestamp(a)}-{timestamp(b)}" for a, b in spans)
        lines.append(f"{picture} shows a previously generated view of this scene.")
        keep.append(
            f"{picture}: partially_preserved - recall its surface materials, colors and lighting "
            f"when these structures reappear at {times} in <Video 1>. Follow the current camera."
        )
    sections = {
        "subject_definitions": "\n".join(lines),
        "summary": f"[{tasks}] {head.strip()}",
        "retention_analysis": "\n".join(keep),
        "detailed_description": detail,
        "overall_soundscape": "N/A",
        "non_diegetic_music": "N/A",
    }
    return "\n\n".join(f"{key}:\n{value}" for key, value in sections.items())


def timestamp(seconds):
    minutes, milliseconds = divmod(round(seconds * 1000), 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
