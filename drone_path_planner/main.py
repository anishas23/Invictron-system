import matplotlib.pyplot as plt
import numpy as np
import heapq
import cv2
import os


# ---------- A* Path Planning ----------
class AStarPlanner:
    def __init__(self, grid):
        self.grid = grid
        self.n, self.m = grid.shape
        self.directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, down, left, right

    def is_valid(self, x, y):
        return 0 <= x < self.n and 0 <= y < self.m and self.grid[x][y] == 0

    def heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def plan(self, start, goal):
        open_list = [(self.heuristic(start, goal), 0, start, [])]
        visited = set()

        while open_list:
            est_cost, cost, current, path = heapq.heappop(open_list)
            if current in visited:
                continue
            visited.add(current)

            path = path + [current]

            if current == goal:
                return path

            for dx, dy in self.directions:
                nx, ny = current[0] + dx, current[1] + dy
                if self.is_valid(nx, ny) and (nx, ny) not in visited:
                    heapq.heappush(open_list, (
                        cost + 1 + self.heuristic((nx, ny), goal),
                        cost + 1,
                        (nx, ny),
                        path
                    ))

        return None  # No path found


# ---------- Load image and convert to grid ----------
def image_to_grid(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Map image not found: {image_path}")
    
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Binary threshold: tweak this value if needed
    _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

    # Invert: 0 = free, 1 = obstacle
    binary = 255 - binary
    grid = (binary > 0).astype(np.uint8)

    return grid


# ---------- Visualization ----------
def visualize(grid, path):
    plt.figure(figsize=(8, 8))
    plt.imshow(grid, cmap="gray")
    if path:
        px, py = zip(*path)
        plt.plot(py, px, color="red", linewidth=2)
    plt.title("A* Path Planning")
    plt.gca().invert_yaxis()
    plt.grid(True)
    plt.show()


# ---------- Main ----------
if __name__ == "__main__":
    print("Running Drone Path Pl
