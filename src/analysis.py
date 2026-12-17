import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def project(z, seed=42):
    from sklearn.manifold import TSNE
    return {"t-SNE": TSNE(n_components=2, random_state=seed, perplexity=min(30, len(z) // 20),
                          n_jobs=-1).fit_transform(z)}


def plot_latent(proj, groups, labels, out_path):
    """Projections coloured by groups; labels maps each group index to its legend name."""
    fig, axes = plt.subplots(1, len(proj), figsize=(9 * len(proj), 7.5), squeeze=False)
    cmap = plt.get_cmap("tab20" if len(labels) <= 20 else "hsv")
    for ax, (name, p) in zip(axes[0], proj.items()):
        for i, k in enumerate(sorted(labels)):
            mask = groups == k
            if mask.any():
                ax.scatter(p[mask, 0], p[mask, 1], s=max(6, 8000 / len(p)), alpha=0.7, color=cmap(i / len(labels)),
                           label=f"{k} {labels[k]} ({mask.sum()})")
        ax.set_title(f"{name}, {len(p)} reads")
        ax.axis("off")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, markerscale=3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
