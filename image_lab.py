"""Image Lab: the CV lab tasks in one app. Run: python image_lab.py"""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from predict import Detector

ROOT = Path(__file__).resolve().parent
FACES, GALLERY = ROOT / "faces", ROOT / "gallery"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def gray(img): return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
def norm(a): return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
def read(path):
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return None if a is None else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
def files(folder):
    return [p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]

def basics(img, _):
    return cv2.resize(gray(img), None, fx=.5, fy=.5), f"Shape {img.shape}, mean {img.mean():.1f}"

def negative(img, _): return 255 - img, "s = 255 - r"

def contrast(img, _):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    stretched, gamma = norm(img), np.uint8(255 * (img / 255) ** 0.5)
    return np.hstack([stretched, gamma, cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)]), "Stretch | Gamma 0.5 | CLAHE"

def edges(img, _):
    g = cv2.GaussianBlur(gray(img), (5, 5), 0)
    sobel = norm(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)))
    lap = cv2.convertScaleAbs(cv2.Laplacian(g, cv2.CV_16S))
    kx = np.array([[-1, 0, 1]] * 3, np.float32)
    prewitt = norm(cv2.magnitude(cv2.filter2D(g, cv2.CV_32F, kx), cv2.filter2D(g, cv2.CV_32F, kx.T)))
    return np.hstack([sobel, prewitt, lap, cv2.Canny(g, 80, 160)]), "Sobel | Prewitt | Laplacian | Canny"

def contour_count(img, _):
    g = cv2.GaussianBlur(gray(img), (5, 5), 0)
    e = cv2.morphologyEx(cv2.Canny(g, 50, 150), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    found = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    found = [c for c in found if cv2.contourArea(c) > 0.002 * g.size]
    out = cv2.drawContours(img.copy(), found, -1, (255, 0, 0), 3)
    return out, f"Contour count: {len(found)}"

def find_faces(img):
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return cascade.detectMultiScale(gray(img), 1.1, 5, minSize=(60, 60))

def face_vec(img, box):
    x, y, w, h = box
    v = cv2.equalizeHist(cv2.resize(gray(img)[y:y+h, x:x+w], (100, 100))).astype(float).ravel()
    return (v - v.mean()) / (v.std() + 1e-6)

def faces(img, _):
    known = []
    for p in files(FACES):
        a = read(p)
        if a is not None:
            known += [(p.parent.name, face_vec(a, b)) for b in find_faces(a)[:1]]
    out, names = img.copy(), []
    for x, y, w, h in find_faces(img):
        v = face_vec(img, (x, y, w, h))
        score, name = max(((v @ k / v.size, n) for n, k in known), default=(0, "unknown"))
        name = name if score > .5 else "unknown"
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 255, 0), 3)
        cv2.putText(out, name, (x, max(20, y-8)), 0, .8, (0, 255, 0), 2)
        names.append(f"{name} ({score:.2f})")
    return out, f"{len(names)} face(s): {', '.join(names)}. Enrolled photos: {len(known)}"

def gabor(img, _):
    g, maps, text = gray(img).astype(np.float32) / 255, [], []
    for deg in (0, 45, 90, 135):
        k = cv2.getGaborKernel((31, 31), 4, np.radians(deg), 10, .5, 0)
        r = cv2.filter2D(g, cv2.CV_32F, k - k.mean())
        maps.append(norm(np.abs(r)))
        text.append(f"{deg} deg: mean {np.abs(r).mean():.3f}, var {r.var():.3f}")
    return np.hstack(maps), "\n".join(text)

def cbir(img, _):
    def hist(a):
        h = cv2.calcHist([cv2.cvtColor(a, cv2.COLOR_RGB2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
        return cv2.normalize(h, h)
    q, found = hist(img), []
    for p in files(GALLERY):
        a = read(p)
        if a is not None:
            found.append((cv2.compareHist(q, hist(a), cv2.HISTCMP_CORREL), p.name, a))
    if not found: return img, "Add images to the 'gallery' folder first."
    top = sorted(found, key=lambda r: -r[0])[:4]
    return np.hstack([cv2.resize(a, (250, 250)) for _, _, a in top]), "\n".join(f"{n}: {s:.2f}" for s, n, _ in top)

@lru_cache
def detector(): return Detector()

def detect(img, _):
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    found = detector().detect(bgr, .25)
    return cv2.cvtColor(detector().draw(bgr, found), cv2.COLOR_BGR2RGB), f"{len(found)} object(s)"

def pso(img, template):
    if template is None: return img, "Upload a template (a crop of the image) in the second box."
    g, t = [cv2.GaussianBlur(gray(a), (0, 0), 3) for a in (img, template)]
    h, w = t.shape
    high = np.array([g.shape[1] - w, g.shape[0] - h])
    if min(high) < 0: return img, "The template must be smaller than the image."
    def fit(p):
        x, y = p.astype(int)
        return np.nan_to_num(cv2.matchTemplate(g[y:y+h, x:x+w], t, cv2.TM_CCOEFF_NORMED)[0, 0])
    rng = np.random.default_rng(1)
    pos = rng.random((400, 2)) * high
    vel = np.zeros_like(pos)
    best, score = pos.copy(), np.array([fit(p) for p in pos])
    for _i in range(60):
        lead = best[score.argmax()]
        r1, r2 = rng.random((2, 400, 2))
        vel = .7 * vel + 1.5 * r1 * (best - pos) + 1.5 * r2 * (lead - pos)
        pos = np.clip(pos + vel, 0, high)
        now = np.array([fit(p) for p in pos])
        better = now > score
        best[better], score[better] = pos[better], now[better]
    x, y = best[score.argmax()].astype(int)
    out = cv2.rectangle(img.copy(), (int(x), int(y)), (int(x+w), int(y+h)), (255, 0, 0), 3)
    return out, f"PSO best match at ({x}, {y}), score {score.max():.2f}"

def patterns(img, _):
    X, y = load_digits(return_X_y=True)
    a, b, ya, yb = train_test_split(X, y, random_state=42, stratify=y)
    sc = StandardScaler().fit(a)                       # auto scaling
    a, b = sc.transform(a), sc.transform(b)
    means = np.array([a[ya == c].mean(0) for c in range(10)])
    weight = means.var(0); weight /= weight.max()     # feature weighting
    knn = lambda u, v: KNeighborsClassifier(5).fit(u, ya).score(v, yb)
    two = PCA(2).fit(a)
    pts = two.transform(a)
    ids = KMeans(10, n_init=10, random_state=0).fit_predict(a)   # cluster analysis
    plot = np.full((500, 500, 3), 255, np.uint8)
    xy = (norm(pts).astype(float) / 255 * 480 + 10).astype(int)
    colors = cv2.applyColorMap(np.uint8(np.arange(10) * 25).reshape(10, 1), cv2.COLORMAP_HSV).reshape(-1, 3)
    for (px, py), c in zip(xy, ids):
        cv2.circle(plot, (int(px), int(py)), 3, colors[c].tolist(), -1)
    net = MLPClassifier((64,), max_iter=500, random_state=0).fit(a, ya)
    g = gray(img).astype(float); g -= g.mean()
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(g)) ** 2).real)   # auto correlation
    ac = cv2.resize(norm(ac), (500, 500))
    return np.hstack([plot, cv2.cvtColor(ac, cv2.COLOR_GRAY2RGB)]), (
        "Left: PCA + K-means (digits dataset). Right: auto correlation of your image.\n"
        f"KNN {knn(a, b):.1%} | weighted KNN {knn(a*weight, b*weight):.1%} | neural network {net.score(b, yb):.1%}\n"
        f"PCA 2 components keep {two.explained_variance_ratio_.sum():.1%} of variance")

@lru_cache
def resnet():
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    w = ResNet18_Weights.DEFAULT
    return torch, resnet18(weights=w).eval(), w.meta["categories"]

def gradcam(img, _):
    torch, net, names = resnet()
    mean, std = np.array([.485, .456, .406]), np.array([.229, .224, .225])
    x = (cv2.resize(img, (224, 224)) / 255 - mean) / std
    x = torch.tensor(x.transpose(2, 0, 1)[None], dtype=torch.float32)
    keep = {}
    hook = net.layer4.register_forward_hook(lambda m, i, o: keep.update(a=o))
    scores = net(x); hook.remove()
    k = int(scores.argmax())
    grad = torch.autograd.grad(scores[0, k], keep["a"])[0]
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * keep["a"]).sum(1))[0].detach().numpy()
    cam = norm(cv2.resize(cam, (img.shape[1], img.shape[0])))
    heat = cv2.cvtColor(cv2.applyColorMap(cam, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    mask = (cam > 127)[..., None]
    return np.hstack([cv2.addWeighted(img, .6, heat, .4, 0), img * mask]), f"ResNet18 class: {names[k]}. Heatmap | Segmented region"

def fit_square(mask):
    pts = cv2.findNonZero(mask)
    if pts is None: return None
    x, y, w, h = cv2.boundingRect(pts)
    s = max(w, h) + 4
    canvas = np.zeros((s, s), np.uint8)
    canvas[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = mask[y:y+h, x:x+w]
    return cv2.resize(canvas, (28, 28), interpolation=cv2.INTER_AREA).ravel() / 255

@lru_cache
def char_net():
    X, y, rng = [], [], np.random.default_rng(0)
    for c in CHARS:
        for _i in range(200):
            m = np.zeros((100, 100), np.uint8)
            cv2.putText(m, c, (25, 75), int(rng.choice([0, 2, 3, 4])), 2, 255, int(rng.integers(2, 7)))
            rot = cv2.getRotationMatrix2D((50, 50), rng.uniform(-10, 10), 1)
            X.append(fit_square(cv2.warpAffine(m, rot, (100, 100)))); y.append(c)
    return MLPClassifier((128,), max_iter=60, random_state=0).fit(X, y)

def characters(img, _):
    mask = cv2.threshold(gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if mask.mean() > 127: mask = 255 - mask
    contours, _h = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out, text = img.copy(), ""
    for x, y, w, h in sorted(cv2.boundingRect(c) for c in contours):
        if h < 15: continue
        c = char_net().predict([fit_square(mask[y:y+h, x:x+w])])[0]
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 160, 0), 2)
        text += c
    return out, f"Read (left to right, single line): {text}"

TASKS = {"1 Python/OpenCV basics": basics, "2 Image negative": negative, "3 Contrast enhancement": contrast,
         "4 Edge detection": edges, "5 Face detection and recognition": faces, "6 Gabor features": gabor,
         "7 Image retrieval (CBIR)": cbir, "8 Object detection": detect, "9 Particle swarm optimization": pso,
         "10 Pattern recognition": patterns, "11 Grad-CAM segmentation": gradcam,
         "12 Digit and letter recognition": characters,
         "13 Contour counting (classical)": contour_count}

def run(task, img, template):
    if img is None: return None, "Upload an image first."
    try: return TASKS[task](img, template)
    except Exception as e: return None, f"Error: {e}"

if __name__ == "__main__":
    import gradio as gr
    FACES.mkdir(exist_ok=True); GALLERY.mkdir(exist_ok=True)
    gr.Interface(run, [gr.Dropdown(list(TASKS), value=list(TASKS)[0], label="Task"),
                       gr.Image(label="Image", image_mode="RGB"),
                       gr.Image(label="Template (PSO only)", image_mode="RGB")],
                 [gr.Image(label="Result"), gr.Textbox(label="Details")], title="Image Lab").launch(inbrowser=True)
