import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def project(z, seed=42):
    from sklearn.manifold import TSNE
    return {"t-SNE": TSNE(n_components=2, random_state=seed).fit_transform(z)}


def plot_latent(proj, groups, labels, out_path, title=None):
    fig, axes = plt.subplots(1, len(proj), figsize=(15, 8), squeeze=False)
    cmap = plt.get_cmap("tab20" if len(labels) <= 20 else "hsv")
    for ax, (name, p) in zip(axes[0], proj.items()):
        for i, k in enumerate(sorted(labels)):
            mask = groups == k
            if mask.any():
                ax.scatter(p[mask, 0], p[mask, 1], s=6, alpha=0.5, color=cmap(i / len(labels)), label=labels[k])
        ax.set_title(title or f"{name}, {len(p)} reads", fontsize=22)
        ax.margins(0.02)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.66, top=0.93, bottom=0.01)
    fig.legend(*axes[0, -1].get_legend_handles_labels(), loc="center right", fontsize=16, markerscale=3, frameon=False)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
