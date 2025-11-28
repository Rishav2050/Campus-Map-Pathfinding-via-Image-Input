import cv2
import numpy as np
from skimage.morphology import skeletonize
import networkx as nx
from math import hypot
import matplotlib.pyplot as plt

clicked_points = []

def click_event(event, x, y, flags, param):
    global clicked_points
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y))
        print(f"Clicked: {x}, {y}")


def endpoints_and_junctions(skel):
    H, W = skel.shape
    endpoints = []
    junctions = []

    neigh = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    for y in range(1, H-1):
        for x in range(1, W-1):
            if not skel[y, x]:
                continue
            cnt = 0
            for dy, dx in neigh:
                if skel[y+dy, x+dx]:
                    cnt += 1
            if cnt == 1:
                endpoints.append((x, y))
            elif cnt >= 3:
                junctions.append((x, y))

    return endpoints, junctions


def build_graph_from_skeleton(skel):
    endpoints, junctions = endpoints_and_junctions(skel)
    node_points = set(endpoints + junctions)

    H, W = skel.shape
    visited = np.zeros_like(skel, dtype=bool)
    G = nx.Graph()

    for n in node_points:
        G.add_node(n, pos=n)

    def neighbors(pt):
        x, y = pt
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                if dx == 0 and dy == 0:
                    continue
                xx, yy = x + dx, y + dy
                if 0 <= xx < W and 0 <= yy < H and skel[yy, xx]:
                    yield (xx, yy)

    for node in list(node_points):
        for nb in neighbors(node):
            if nb in node_points:
                if not G.has_edge(node, nb):
                    w = hypot(nb[0]-node[0], nb[1]-node[1])
                    G.add_edge(node, nb, weight=w)
                continue

            path = [node, nb]
            prev = node
            cur = nb

            while True:
                visited[cur[1], cur[0]] = True
                nxt = [c for c in neighbors(cur) if c != prev]

                if len(nxt) == 0:
                    endpt = cur
                    if not G.has_node(endpt):
                        G.add_node(endpt, pos=endpt)
                    w = sum(hypot(path[i+1][0]-path[i][0], path[i+1][1]-path[i][1]) for i in range(len(path)-1))
                    G.add_edge(node, endpt, weight=w)
                    break

                next_node = None
                for n in nxt:
                    if n in node_points:
                        next_node = n
                        break

                if next_node:
                    path.append(next_node)
                    w = sum(hypot(path[i+1][0]-path[i][0], path[i+1][1]-path[i][1]) for i in range(len(path)-1))
                    if not G.has_edge(node, next_node):
                        G.add_edge(node, next_node, weight=w)
                    break

                prev = cur
                cur = nxt[0]
                path.append(cur)

    return G


def map_to_graph(img_path, debug=False):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    
    lower = np.array([0, 0, 180])  
    upper = np.array([180, 60, 255])
    mask = cv2.inRange(hsv, lower, upper)

  
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    
    clean_bool = (clean > 0).astype(np.uint8)
    skel = skeletonize(clean_bool).astype(np.uint8)
    skel_bool = skel.astype(bool)

    
    G = build_graph_from_skeleton(skel_bool)

    if debug:
        vis = img.copy()

       
        for y, x in np.argwhere(skel_bool):
            vis[y, x] = (0, 255, 0)

       
        for (x, y) in G.nodes():
            cv2.circle(vis, (x, y), 3, (0, 0, 255), -1)

        cv2.imshow("skeleton+nodes", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return img, G



def closest_node(G, point):
    best = None
    bestd = 1e9
    for n in G.nodes():
        d = hypot(n[0] - point[0], n[1] - point[1])
        if d < bestd:
            best = n
            bestd = d
    return best


def astar_path(G, start_node, end_node):
    return nx.astar_path(
        G, start_node, end_node,
        heuristic=lambda u, v: hypot(u[0]-v[0], u[1]-v[1]),
        weight='weight'
    )



def draw_path_on_image(img, path, out="route.png"):
    out_img = img.copy()
    for i in range(len(path)-1):
        x1,y1 = path[i]
        x2,y2 = path[i+1]
        cv2.line(out_img, (x1,y1), (x2,y2), (0,0,255), 4)
    cv2.imwrite(out, out_img)
    print("Saved:", out)


if __name__ == "__main__":
    IMG = "map.png"   

    img, G = map_to_graph(IMG, debug=True)

    print("\nClick START and END points on the displayed image window.")

    cv2.imshow("Select points", img)
    cv2.setMouseCallback("Select points", click_event)

    while True:
        if len(clicked_points) >= 2:
            break
        cv2.waitKey(1)

    cv2.destroyAllWindows()

    start_pt = clicked_points[0]
    end_pt = clicked_points[1]

    print("Start:", start_pt)
    print("Goal:", end_pt)

    start_node = closest_node(G, start_pt)
    end_node = closest_node(G, end_pt)

    print("Mapped Start Node:", start_node)
    print("Mapped End Node:", end_node)

    path = astar_path(G, start_node, end_node)

    draw_path_on_image(img, path, "final_route.png")
