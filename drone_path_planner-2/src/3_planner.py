# src/3_planner.py
import numpy as np
import heapq
import matplotlib.pyplot as plt
import cv2
from utils import load_image, show_overlay
import os

class AStar:
    def __init__(self, grid):
        self.grid = grid
        self.n, self.m = grid.shape
        self.dirs = [(-1,0), (1,0), (0,-1), (0,1)]

    def heuristic(self, a, b):
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    def valid(self, x, y):
        return 0 <= x < self.n and 0 <= y < self.m and self.grid[x][y] == 1

    def search(self, start, goal):
        pq = [(0 + self.heuristic(start, goal), 0, start, [])]
        visited = set()

        while pq:
            est, cost, curr, path = heapq.heappop(pq)
            if curr in visited:
                continue
            visited.add(curr)
            path = path + [curr]

            if curr == goal:
                return path

            for dx, dy in self.dirs:
                nx, ny = curr[0] + dx, curr[1] + dy
                if self.valid(nx, ny) and (nx, ny) not in visited:
                    heapq.heappush(pq, (cost + 1 + self.heuristic((nx, ny), goal), cost + 1, (nx, ny), path))
        return None

# Load grid
grid = np.load(os.path.join("data", "grid.npy"))
start = (10, 10)
goal = (grid.shape[0] - 10, grid.shape[1] - 10)

planner = AStar(grid)
path = planner.search(start, goal)

if path:
    print("✅ Path found!")
    # Overlay on image
    original = load_image(os.path.join("data", "kanpur_lucknow.jpg"), resize=grid.shape[::-1])
    result = show_overlay(original, path)
    cv2.imwrite(os.path.join("data", "path_overlay.jpg"), result)
    print("📍 Saved: path_overlay.jpg")

    # Show it
    px, py = zip(*path)
    plt.imshow(grid, cmap="gray")
    plt.plot(py, px, color='red')
    plt.title("Planned Path")
    plt.show()
else:
    print("❌ No path found.")
