from dataclasses import dataclass


@dataclass
class DrawStyle:
    keypoint_radius: int = 6
    stick_width: int = 5
    hand_line_thickness: int = 2
    face_keypoint_radius: int | None = None
    hand_keypoint_radius: int | None = None
    show_face: bool = True
    show_hands: bool = True
    show_joints: bool = True
    use_colors: bool = True

    @property
    def effective_face_keypoint_radius(self) -> int:
        return self.keypoint_radius if self.face_keypoint_radius is None else self.face_keypoint_radius

    @property
    def effective_hand_keypoint_radius(self) -> int:
        return self.keypoint_radius if self.hand_keypoint_radius is None else self.hand_keypoint_radius

    @property
    def point_color(self) -> tuple[int, int, int]:
        return (255, 255, 255)

    def body_limb_colors(self) -> list[list[int]]:
        if not self.use_colors:
            white = [255, 255, 255]
            return [white] * 18
        return [
            [255, 0, 0],
            [255, 85, 0],
            [255, 170, 0],
            [255, 255, 0],
            [170, 255, 0],
            [85, 255, 0],
            [0, 255, 0],
            [0, 255, 85],
            [0, 255, 170],
            [0, 255, 255],
            [0, 170, 255],
            [0, 85, 255],
            [0, 0, 255],
            [85, 0, 255],
            [170, 0, 255],
            [255, 0, 255],
            [255, 0, 170],
            [255, 0, 85],
        ]

    def hand_line_color(self, edge_index: int, num_edges: int) -> tuple[int, int, int]:
        if not self.use_colors:
            return (255, 255, 255)
        import matplotlib

        rgb = matplotlib.colors.hsv_to_rgb([edge_index / float(num_edges), 1.0, 1.0]) * 255
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]))

    def hand_point_color(self) -> tuple[int, int, int]:
        if not self.use_colors:
            return (255, 255, 255)
        return (0, 0, 255)
