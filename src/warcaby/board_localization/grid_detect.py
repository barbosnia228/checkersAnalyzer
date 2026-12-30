"""Автоматический поиск ігрового поля (Etap 1) -- без кліків.

Метод (описується у звіті як формули/псевдокод):
  1. Кандидати: «седлові точки» -- X-перехрестя, де сходяться чотири клітинки (дві темні, дві світлі).
     Відгук = -det(Hessian) згладженого зображення (додатний у сідлі, ~0 на краях, від'ємний у плямах).
  2. Решітка: RANSAC по гомографії. Беремо 4 сусідні кандидати, вважаємо їх кутами однієї клітинки
     (одиничний квадрат), проектуємо решту; inlier = точка, що потрапила біля цілого вузла решітки.
     Потім ітеративно уточнюємо H по inlier-ах (МНК) і розширюємо радіус.
  3. Вікно 7x7: серед усіх вікон 7x7 у знайденій решітці беремо те, що містить найбільше inlier-ів.
  4. Зовнішні кути поля = екстраполяція решітки на ±1 клітинку від вікна.

Працює, коли видно хоча б ~15-20 з 49 внутрішніх перехресть (фігури та руки частково закривають).
Повертає (corners TL,TR,BR,BL | None, confidence 0..1, debug dict).
"""

from __future__ import annotations

import cv2
import numpy as np

from .homography import order_corners


def saddle_candidates(gray: np.ndarray, sigma: float | None = None, max_pts: int = 500, nms: int = 7):
    h, w = gray.shape
    sigma = sigma or max(1.5, min(h, w) / 260.0)
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    ixx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    iyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    ixy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    resp = np.maximum(-(ixx * iyy - ixy * ixy), 0)
    # відсікаємо сідла, де є сильна «плямова» кривизна (центри кіл, краї фігур)
    resp[(ixx * iyy) > 0] *= 0.3
    dil = cv2.dilate(resp, np.ones((nms, nms), np.uint8))
    thr = 0.04 * resp.max()
    ys, xs = np.nonzero((resp == dil) & (resp > thr))
    order = np.argsort(-resp[ys, xs])[:max_pts]
    pts = np.stack([xs[order], ys[order]], axis=1).astype(np.float32)
    if len(pts) == 0:
        return pts.reshape(0, 2), resp
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)
    cv2.cornerSubPix(gray.astype(np.uint8) if gray.dtype != np.uint8 else gray, pts.reshape(-1, 1, 2), (4, 4), (-1, -1), crit)
    return pts, resp


def checker_candidates(gray: np.ndarray, s: int = 7, max_pts: int = 600, thr_frac: float = 0.25):
    """Кандидати-перехрестя через «шахівницевий» фільтр: ядро 2s x 2s зі знаками (+ - / - +).
    Відгук |I * K| великий лише в X-перехресті чотирьох клітинок і ~0 на прямих краях (рамка, шов, стіл),
    на відміну від -det(Hessian), який на дошці з НИЗЬКИМ контрастом клітинок тонув у сильних краях.
    s -- чверть-розмір ядра (px); має бути не більшим за клітинку: беремо кілька масштабів."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(1.0, s / 5))
    k = np.ones((2 * s, 2 * s), np.float32)
    k[:s, s:] = -1
    k[s:, :s] = -1
    k /= (2 * s) ** 2
    resp = np.abs(cv2.filter2D(g, cv2.CV_32F, k))
    nms = max(5, s)
    dil = cv2.dilate(resp, np.ones((nms, nms), np.uint8))
    pos = resp[resp > 0]
    if len(pos) == 0:
        return np.zeros((0, 2), np.float32), resp
    thr = thr_frac * np.percentile(pos, 99.5)
    ys, xs = np.nonzero((resp == dil) & (resp > thr))
    order = np.argsort(-resp[ys, xs])[:max_pts]
    pts = np.stack([xs[order], ys[order]], axis=1).astype(np.float32)
    if len(pts):
        g8 = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
        cv2.cornerSubPix(g8, pts.reshape(-1, 1, 2), (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01))
    return pts, resp


def _project(H, pts):
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)


def _refine(H, pts):
    """Ітеративне уточнення гомографії (піксель -> решітка) по inlier-ах з розширенням радіуса."""
    for radius, tol in ((4, 0.2), (6, 0.18), (9, 0.15), (13, 0.12), (13, 0.10)):
        q = _project(H, pts)
        lat = np.round(q)
        ok = (np.abs(q - lat).max(1) < tol) & (np.abs(lat).max(1) <= radius)
        if ok.sum() < 8 or len(np.unique(lat[ok], axis=0)) < 8:
            return None
        Hn, _ = cv2.findHomography(pts[ok], lat[ok].astype(np.float32), 0)
        if Hn is None:
            return None
        H = Hn
    return H


def _final_inliers(H, pts):
    q = _project(H, pts)
    lat = np.round(q)
    err = np.abs(q - lat).max(1)
    ok = np.nonzero((err < 0.12) & (np.abs(lat).max(1) <= 20))[0]
    best_for = {}
    for idx in ok:                       # по одній точці на вузол решітки (найближча)
        key = (int(lat[idx, 0]), int(lat[idx, 1]))
        if key not in best_for or err[idx] < err[best_for[key]]:
            best_for[key] = idx
    sel = np.array(sorted(best_for.values()), dtype=int)
    return sel, q, lat, err


def _sample(img: np.ndarray, p) -> float:
    h, w = img.shape
    x = float(np.clip(p[0], 0, w - 1))
    y = float(np.clip(p[1], 0, h - 1))
    return float(img[int(round(y)), int(round(x))])


def _edge_strength(gray_blur: np.ndarray, p0: np.ndarray, p1: np.ndarray, n: int = 9) -> float:
    """Контраст «ліворуч/праворуч» вздовж відрізка p0-p1. Вздовж справжньої лінії сітки сусідні клітинки різного
    кольору (великий контраст); вздовж діагоналі клітинки обидві сторони -- та сама клітинка (контраст ~0)."""
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length < 8:
        return 0.0
    t = d / length
    nrm = np.array([-t[1], t[0]])
    delta = 0.12 * length
    vals = []
    for s_ in np.linspace(0.2, 0.8, n):
        p = p0 + d * s_
        vals.append(abs(_sample(gray_blur, p + nrm * delta) - _sample(gray_blur, p - nrm * delta)))
    return float(np.mean(vals))


def _canonicalize_basis(H: np.ndarray, lat: np.ndarray, gray_blur: np.ndarray):
    """Обрати за осі решітки ДІЙСНІ лінії сітки (а не діагоналі/скошений базис).

    RANSAC міг вибрати як «клітинку» паралелограм з іншим, але теж цілочисельним базисом (скошена нумерація):
    вузли ті самі, проте вікно 9x9 у таких координатах уже не квадрат. Лікуємо: серед векторів
    (1,0),(0,1),(1,1),(1,-1) беремо два найсильніші за контрастом вздовж лінії з |det| = 1.
    Повертає (H_new, M_inv) -- нова гомографія піксель->решітка та цілочисельна матриця перетворення міток.
    """
    Hinv = np.linalg.inv(H)
    c = np.round(lat.mean(0)).astype(int)
    cands = [(1, 0), (0, 1), (1, 1), (1, -1)]
    score = {}
    for w in cands:
        vals = []
        for bx in range(-2, 3):
            for by in range(-2, 3):
                b = c + np.array([bx, by])
                p0, p1 = _project(Hinv, np.array([b, b + np.array(w)], np.float32))
                vals.append(_edge_strength(gray_blur, p0, p1))
        score[w] = float(np.mean(vals))
    order = sorted(cands, key=lambda w: -score[w])
    u = order[0]
    v = next((w for w in order[1:] if abs(u[0] * w[1] - u[1] * w[0]) == 1), None)
    if v is None:
        return H, np.eye(2, dtype=int)
    M = np.array([[u[0], v[0]], [u[1], v[1]]])           # стовпці -- нові базисні вектори у старих координатах
    Minv = np.rint(np.linalg.inv(M)).astype(int)
    T = np.eye(3)
    T[:2, :2] = Minv
    return T @ H, Minv


def _fit_lattice(pts: np.ndarray, iters: int = 4000, seed: int = 0, top_k: int = 20, gray_blur: np.ndarray | None = None):
    """RANSAC: гомографія H (піксель -> координати решітки), для якої найбільше точок лежать на цілих вузлах.

    Нюанс: гіпотеза з однієї клітинки погано екстраполюється (шум росте з відстанню), тому «рідша»
    решітка (2x2 клітинки, діагональна підрешітка) локально виглядає надійніше. Тож: беремо top_k
    локальних гіпотез, КОЖНУ уточнюємо на всю дошку й обираємо за підсумковою якістю.
    """
    rng = np.random.default_rng(seed)
    n = len(pts)
    if n < 12:
        return None
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    knn = np.argsort(d2, axis=1)[:, 1:9]
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    cands = []
    for _ in range(iters):
        i = int(rng.integers(n))
        j, k, m = rng.choice(knn[i], 3, replace=False)
        quad = pts[[i, j, k, m]]
        c = quad.mean(0)
        quad = quad[np.argsort(np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0]))]
        if cv2.contourArea(quad) < 30 or not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            continue
        sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        if sides.max() > 3.0 * sides.min():
            continue
        try:
            H = cv2.getPerspectiveTransform(quad, unit)
        except cv2.error:
            continue
        q = _project(H, pts)
        near = np.abs(q).max(1) <= 2.2
        err = np.abs(q - np.round(q)).max(1)
        uniq = len(np.unique(np.round(q[near & (err < 0.2)]), axis=0))
        between = int((near & (err > 0.3)).sum())
        cands.append((uniq - 0.25 * between, H))
    if not cands:
        return None
    cands.sort(key=lambda t: -t[0])
    best = (-1e9, None)
    for _, H in cands[:top_k]:
        Hr = _refine(H, pts)
        if Hr is None:
            continue
        sel, q, lat, err = _final_inliers(Hr, pts)
        if len(sel) < 8:
            continue
        # Фінальна оцінка = кількість вузлів. Справжня (найдрібніша) решітка пояснює більше точок, ніж
        # рідка (2x2, діагональна); штраф за «між вузлами» тут шкодить (контури фігур дають зайві сідла).
        score = float(len(sel))
        if score > best[0]:
            best = (score, (Hr, sel, lat))
    if best[1] is None:
        return None
    Hr, sel, lat = best[1]
    lat_sel = lat[sel].astype(int)
    if gray_blur is not None:
        Hr, Minv = _canonicalize_basis(Hr, lat_sel, gray_blur)
        lat_sel = (Minv @ lat_sel.T).T
    return Hr, pts[sel], lat_sel


def _largest_component(lat: np.ndarray) -> np.ndarray:
    """Індекси вузлів найбільшої зв'язної (8-сусідство) компоненти решітки -- відсікає випадковий «сміття»."""
    nodes = {tuple(v): i for i, v in enumerate(lat)}
    seen, best = set(), []
    for start in nodes:
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            comp.append(nodes[cur])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cur[0] + dx, cur[1] + dy)
                    if nb in nodes and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        if len(comp) > len(best):
            best = comp
    return np.array(best, dtype=int)


def _cell_luma(gray_blur: np.ndarray, Hinv: np.ndarray, ci: int, cj: int):
    """Яскравість клітинки (ci, cj) у координатах решітки: середнє по 4 точках біля КУТІВ клітинки
    (там фігур немає, видно «чистий» колір поля). None, якщо вибірка поза кадром."""
    h, w = gray_blur.shape
    offs = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]], np.float32)
    pts = _project(Hinv, offs + np.array([ci, cj], np.float32))
    if (pts[:, 0] < 0).any() or (pts[:, 1] < 0).any() or (pts[:, 0] > w - 1).any() or (pts[:, 1] > h - 1).any():
        return None
    return float(np.mean([gray_blur[int(round(y)), int(round(x))] for x, y in pts]))


def _alternation_score(gray_blur: np.ndarray, Hinv: np.ndarray, ox: int, oy: int) -> float:
    """Частка пар сусідніх клітинок у вікні 8x8 (клітинки між вузлами ox-1..ox+7), що контрастують.

    На справжній дошці сусідні клітинки темна/світла контрастують; за межами дошки (стіл, рамка) -- ні.
    """
    lum = {}
    for a in range(8):
        for b in range(8):
            lum[(a, b)] = _cell_luma(gray_blur, Hinv, ox - 1 + a, oy - 1 + b)
    vals = [v for v in lum.values() if v is not None]
    if len(vals) < 40:
        return 0.0
    thr = 0.35 * (np.percentile(vals, 90) - np.percentile(vals, 10))   # поріг контрасту відносно розкиду яскравості
    good = total = 0
    for a in range(8):
        for b in range(8):
            for da, db in ((1, 0), (0, 1)):
                n = (a + da, b + db)
                if n[0] > 7 or n[1] > 7 or lum[(a, b)] is None or lum[n] is None:
                    continue
                total += 1
                good += abs(lum[(a, b)] - lum[n]) > thr
    return good / total if total else 0.0


def _quad_is_sane(c: np.ndarray, w: int, h: int) -> bool:
    """Чотирикутник кутів: опуклий, без виродження, у розумних межах кадру, співмірні сторони."""
    q = c.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(q):
        return False
    area = cv2.contourArea(q)
    if area < 0.01 * w * h or area > 1.5 * w * h:
        return False
    if (c[:, 0] < -0.1 * w).any() or (c[:, 0] > 1.1 * w).any() or (c[:, 1] < -0.1 * h).any() or (c[:, 1] > 1.1 * h).any():
        return False
    sides = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
    return bool(sides.max() / max(sides.min(), 1e-6) < 6.0)


# Методи пошуку кандидатів: ("checker", s) -- шахівницевий фільтр, ("saddle", sigma) -- -det(Hessian).
# Порядок = від найнадійнішого на реальних відео; спиняємось, щойно два методи узгодились.
METHODS = (("checker", 11), ("checker", 4), ("checker", 8), ("checker", 6), ("saddle", 4.5), ("saddle", 6.5), ("saddle", None))


def _agree(a, b, tol_frac: float = 0.03) -> bool:
    diag = float(np.linalg.norm(a[0] - a[2]))
    return float(np.linalg.norm(a - b, axis=1).max()) <= tol_frac * diag


def detect_board_corners(frame: np.ndarray, min_inliers: int = 14, seed: int = 0, methods=METHODS):
    """Знайти 4 зовнішні кути сітки 8x8. Повертає (corners | None, confidence, debug).

    Кілька незалежних методів/масштабів + консенсус. Кожен метод дає свої кандидати-перехрестя й свою решітку;
    обирається група результатів, що збігаються (макс. розбіжність кутів <= 3 % діагоналі), в групі -- найвпевненіший.
    Результат, якого ніхто не підтвердив, отримує впевненість x0.7 (зазвичай відсівається порогом).
    Поки не знайдено двох узгоджених впевнених (>= 0.8) результатів -- пробуємо наступний метод.
    """
    results = []
    dbg = {}
    for kind, param in methods:
        c, conf, dbg = _detect_once(frame, min_inliers, seed, param, kind)
        if c is not None:
            dbg["method"] = (kind, param)
            results.append((order_corners(c), conf, dbg))
            sure = [r for r in results if r[1] >= 0.8]
            if any(sum(_agree(a[0], b[0]) for b in sure) >= 2 for a in sure):
                break
    if not results:
        return None, 0.0, dbg
    groups = [[r for r in results if _agree(r0[0], r[0])] for r0 in results]
    g = max(groups, key=lambda grp: (len(grp), max(r[1] for r in grp)))
    c, conf, dbg = max(g, key=lambda r: r[1])
    dbg["n_agree"] = len(g)
    if len(g) == 1 and len(methods) > 1:
        conf *= 0.7
    return c, float(conf), dbg


def _detect_once(frame: np.ndarray, min_inliers: int, seed: int, param, kind: str = "saddle"):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if kind == "checker":
        pts, _ = checker_candidates(gray, s=int(param))
    else:
        pts, _ = saddle_candidates(gray, sigma=param)
    dbg = {"candidates": pts}
    gray_blur = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    res = _fit_lattice(pts, seed=seed, gray_blur=gray_blur)
    if res is None:
        return None, 0.0, dbg
    H, ipts, ilat = res
    comp = _largest_component(ilat)
    ipts, ilat = ipts[comp], ilat[comp]
    dbg.update(inliers=ipts, lattice=ilat, H=H)
    if len(ipts) < min_inliers:
        return None, 0.0, dbg
    # Вікно 9x9 вузлів = 7x7 внутрішніх перехресть + зовнішнє кільце (межа ігрового поля).
    # 1) кандидати -- вікна з майже максимальною кількістю вузлів;
    # 2) серед них обираємо за чергуванням темних/світлих клітинок (де дошка закінчується).
    i0, j0 = ilat.min(0)
    i1, j1 = ilat.max(0)
    wins = []
    for ox in range(i0 - 7, i1 + 2):
        for oy in range(j0 - 7, j1 + 2):
            inside = ((ilat[:, 0] >= ox - 1) & (ilat[:, 0] <= ox + 7) & (ilat[:, 1] >= oy - 1) & (ilat[:, 1] <= oy + 7))
            wins.append((int(inside.sum()), ox, oy, inside))
    if not wins:
        return None, 0.0, dbg
    max_cnt = max(w[0] for w in wins)
    if max_cnt < min_inliers:
        return None, max_cnt / 81.0, dbg
    Hinv = np.linalg.inv(H)
    best = (-1.0, None)
    for cnt, ox, oy, inside in wins:
        if cnt < 0.8 * max_cnt:
            continue
        alt = _alternation_score(gray_blur, Hinv, ox, oy)
        score = alt + 0.2 * cnt / 81.0
        if score > best[0]:
            best = (score, (cnt, ox, oy, inside, alt))
    cnt, ox, oy, inside, alt = best[1]
    dbg["alternation"] = alt
    # H (решітка -> піксель) стійко (RANSAC) по вузлах вікна, потім екстраполяція на ±1 клітинку
    src = ilat[inside].astype(np.float32)
    dst = ipts[inside]
    Hi, mask = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
    if Hi is None:
        return None, 0.0, dbg
    outer_lat = np.array([[ox - 1, oy - 1], [ox + 7, oy - 1], [ox + 7, oy + 7], [ox - 1, oy + 7]], np.float32)
    corners = order_corners(_project(Hi, outer_lat))
    err = np.linalg.norm(_project(Hi, src) - dst, axis=1)
    n_ok = int((err < 2.5).sum())
    dbg.update(window=(ox, oy), n_window=cnt, n_ok=n_ok, reproj_px=float(np.median(err)))
    h_img, w_img = gray.shape
    if not _quad_is_sane(corners, w_img, h_img):
        dbg["rejected"] = "insane_quad"
        return None, 0.0, dbg
    if alt < 0.6:
        dbg["rejected"] = "no_checker_alternation"
        return None, 0.0, dbg
    conf = min(1.0, n_ok / 36.0) * min(1.0, alt / 0.8)
    return corners, float(conf), dbg
