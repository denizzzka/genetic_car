module genetics.diversity;

import std.algorithm : max, min;
import std.math : isFinite, sqrt;
import std.typecons : Nullable;
import dlib.math.vector : vec3;
import frame.frame : Frame, Node, Beam, AnchorKind;
import genetics.chromosome : Chromosome;
import genetics.selection : Individual;

/// Сетка гистограммы узлов в нормированном габарите каркаса.
private enum size_t nodeGrid = 4;
private enum size_t nodeBins = nodeGrid * nodeGrid * nodeGrid;
/// Четыре квадранта расположения колёс (лево/право, перед/зад).
private enum size_t wheelBins = 4;
/// Габариты (3), центр (3), счётчики (3), радиус колеса, мощность,
/// моторные колёса, средний радиус балки.
private enum size_t scalarBins = 13;
private enum size_t featureCount = scalarBins + nodeBins + wheelBins;

alias FrameFeatures = double[featureCount];

/// Признак формы каркаса для сравнения «насколько машины разные».
/// Масштабы физические и фиксированные: признаки сравнимы между поколениями.
FrameFeatures frameFeatures(const Frame f)
{
    FrameFeatures ft = 0.0;
    if (f.nodes.length == 0)
        return ft;

    double mnx = double.max, mny = double.max, mnz = double.max;
    double mxx = -double.max, mxy = -double.max, mxz = -double.max;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    foreach (n; f.nodes)
    {
        const p = n.pos;
        if (!isFinite(p.x) || !isFinite(p.y) || !isFinite(p.z))
            continue;
        mnx = min(mnx, p.x); mxx = max(mxx, p.x);
        mny = min(mny, p.y); mxy = max(mxy, p.y);
        mnz = min(mnz, p.z); mxz = max(mxz, p.z);
        sx += p.x; sy += p.y; sz += p.z;
    }
    if (mxx < mnx)
        return ft;

    const double n = cast(double) f.nodes.length;
    const dx = mxx - mnx, dy = mxy - mny, dz = mxz - mnz;
    ft[0] = dx / 2.0;
    ft[1] = dy / 2.0;
    ft[2] = dz;
    ft[3] = (sx / n) / 1.0;
    ft[4] = (sy / n) / 1.0;
    ft[5] = (sz / n) / 1.0;
    ft[6] = n / 20.0;
    ft[7] = cast(double) f.beams.length / 20.0;
    ft[8] = cast(double) f.anchors.length / 4.0;

    double radiusSum = 0.0;
    size_t motorWheels;
    foreach (a; f.anchors)
    {
        radiusSum += a.radius;
        if (a.kind == AnchorKind.motorWheel)
            ++motorWheels;
    }
    ft[9] = (f.anchors.length > 0 ? radiusSum / f.anchors.length : 0.0) / 0.3;
    ft[10] = f.motorPower / 100.0;
    ft[11] = cast(double) motorWheels / 4.0;
    if (f.beams.length > 0)
        foreach (b; f.beams)
            if (auto beam = cast(Beam) b)
                ft[12] += beam.radius / 0.05 / cast(double) f.beams.length;

    // Нормированное распределение узлов по габариту: ловит разницу форм
    // при одинаковых размерах и числе узлов.
    foreach (nd; f.nodes)
    {
        const p = nd.pos;
        if (!isFinite(p.x) || !isFinite(p.y) || !isFinite(p.z))
            continue;
        const size_t ix = bin(p.x, mnx, dx);
        const size_t iy = bin(p.y, mny, dy);
        const size_t iz = bin(p.z, mnz, dz);
        ft[scalarBins + (ix * nodeGrid + iy) * nodeGrid + iz] += 2.0 / n;
    }

    const double midX = (mnx + mxx) * 0.5;
    const double midY = (mny + mxy) * 0.5;
    if (f.anchors.length > 0)
        foreach (a; f.anchors)
        {
            const p = f.nodes[a.node].pos;
            const size_t ix = p.x >= midX ? 1 : 0;
            const size_t iy = p.y >= midY ? 1 : 0;
            ft[scalarBins + nodeBins + ix * 2 + iy] += 1.5 / f.anchors.length;
        }

    return ft;
}

private size_t bin(const double v, const double lo, const double span)
{
    if (span <= 1e-9)
        return nodeGrid / 2;
    const size_t k = cast(size_t)((v - lo) / span * nodeGrid);
    return min(k, nodeGrid - 1);
}

/// Расстояние между признаками двух каркасов.
double featureDistance(const FrameFeatures a, const FrameFeatures b)
{
    double sum = 0.0;
    foreach (i; 0 .. featureCount)
    {
        const d = a[i] - b[i];
        sum += d * d;
    }
    return sqrt(sum);
}

/// Все пригодные особи в порядке убывания отличия от уже выбранных:
/// первым чемпион, затем самая непохожая на него и т.д. Клоны идут в конец.
size_t[] diverseOrder(const Individual[] pop)
{
    size_t[] valid;
    FrameFeatures[] feats;
    valid.reserve(pop.length);
    feats.reserve(pop.length);
    foreach (i, e; pop)
    {
        if (e.frame.isNull)
            continue;
        valid ~= i;
        feats ~= frameFeatures(e.frame.get);
    }
    if (valid.length == 0)
        return null;

    size_t[] picked;
    size_t[] chosen;
    picked.reserve(valid.length);
    chosen.reserve(valid.length);

    size_t best = 0;
    foreach (k; 1 .. valid.length)
        if (pop[valid[k]].fitness > pop[valid[best]].fitness)
            best = k;
    picked ~= best;
    chosen ~= valid[best];

    while (chosen.length < valid.length)
    {
        size_t next = size_t.max;
        double bestGap = -1.0;
        foreach (k; 0 .. valid.length)
        {
            bool used;
            foreach (c; chosen)
                if (c == valid[k])
                    used = true;
            if (used)
                continue;
            double gap = double.max;
            foreach (s; picked)
                gap = min(gap, featureDistance(feats[k], feats[s]));
            if (gap > bestGap
                || (gap == bestGap && next != size_t.max
                    && pop[valid[k]].fitness > pop[valid[next]].fitness))
            {
                bestGap = gap;
                next = k;
            }
        }
        picked ~= next;
        chosen ~= valid[next];
    }
    return chosen;
}

/// Индексы `count` наиболее отличающихся особей: жадный farthest-first.
/// Первой берётся лучшая по фитнесу, затем та, что дальше всего от уже
/// выбранных (разрыв по форме), то есть витрина всегда включает чемпиона.
size_t[] distinctPicks(const Individual[] pop, size_t count)
{
    const order = diverseOrder(pop);
    return order[0 .. min(count, order.length)].dup;
}

unittest
{
    Frame a;
    a.nodes ~= Node(vec3(0, 0, 0));
    a.nodes ~= Node(vec3(1, 0, 0));
    a.beams ~= new Beam(0, 1);
    Individual[] clones = [
        Individual(Chromosome.init, Nullable!Frame(a), 0.1f),
        Individual(Chromosome.init, Nullable!Frame(a), 0.9f),
    ];
    assert(distinctPicks(clones, 2) == [1, 0]);
    assert(featureDistance(frameFeatures(a), frameFeatures(a)) < 1e-9);

    Frame wide;
    wide.nodes ~= Node(vec3(-2, 0, 0));
    wide.nodes ~= Node(vec3(2, 0, 0));
    wide.beams ~= new Beam(0, 1);
    Individual[] pop = [
        Individual(Chromosome.init, Nullable!Frame(a), 0.3f),
        Individual(Chromosome.init, Nullable!Frame(a), 0.9f),
        Individual(Chromosome.init, Nullable!Frame(wide), 0.2f),
    ];
    const picks = distinctPicks(pop, 3);
    assert(picks.length == 3);
    assert(picks[0] == 1);
    assert(featureDistance(frameFeatures(pop[picks[1]].frame.get),
        frameFeatures(pop[picks[0]].frame.get)) > 0.1);
}
