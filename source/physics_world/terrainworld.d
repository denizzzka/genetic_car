module physics_world.terrainworld;

import dlib.core.memory;
import dlib.math.vector;

// Имена dlib.math.transformation (up/forward/right — шаблоны) конфликтуют с
// базисом каркаса; нужные оси каркаса переименовываем локально.
import frame.frame : origin, frameForward = forward, frameRight = right;

import physics_world.engine;
import physics_world.terrain;

/**
 * Физическое окно земли вокруг машины.
 *
 * Держит в мире сплошную поверхность из (windowRadius·2+1)² тайлов вокруг
 * фокуса (точка на плоскости каркаса forward×right), сшитую в один
 * heightfield — у выезда за окно тело пересобирается из общего shared-кэша
 * тайлов с новым центром. Каждому инстансу BuggyPhysics — собственный
 * TerrainWorld (у каждого заезда свой мир), кэш высот общий.
 */
final class TerrainWorld
{
    private PhysWorld world_;
    private TerrainSurface terrain_;
    private TerrainConfig cfg_;

    /// Полуширина окна в тайлах: окно (2·R+1)² тайлов, т.е. 5×5 при R = 2.
    private int windowRadius_ = 1;

    /// Сдвиг entire окна в мире: у каждой lane своя копия рельефа.
    private vec3 shift_ = vec3(0.0f, 0.0f, 0.0f);

    /// Единственное ground-тело окна и его центр (номер центрального тайла).
    private PhysBody ground_;
    private PhysShape groundShape_;
    private int groundTx_ = int.max;
    private int groundTy_ = int.max;

    this(PhysWorld world, TerrainSurface terrain, const TerrainConfig cfg)
    {
        world_ = world;
        terrain_ = terrain;
        cfg_ = cfg;
    }

    /// Продвинуть окно за фокусом (точка на плоскости каркаса): ground окна
    /// пересобирается только при смене центрального тайла.
    void updateAround(const vec3 focus)
    {
        const TileIndex c = tileIndexAt(focus, cfg_);

        if (c.tx != groundTx_ || c.ty != groundTy_)
        {
            rebuildGround(c.tx, c.ty);
            groundTx_ = c.tx;
            groundTy_ = c.ty;
        }
    }

    /// Сдвинуть окно: последующая сборка ground встанет на новое место.
    void shiftOrigin(vec3 shift)
    {
        shift_ = shift;
    }

    /// Размер окна в тайлах. Флот строит одно широкое окно на весь заезд,
    /// чтобы не пересобирать землю и не трогать машины при смене тайла.
    void windowRadius(int r)
    {
        if (r > 0)
            windowRadius_ = r;
    }

    int tileX() const @property { return groundTx_; }
    int tileY() const @property { return groundTy_; }

    /// Вернуть окно в состояние снимка: пересобрать ground по сохранённому
    /// центру, а не по текущей позиции мастера после отката.
    void restoreWindow(int tx, int ty)
    {
        if (tx != groundTx_ || ty != groundTy_)
            rebuildGround(tx, ty);
        groundTx_ = tx;
        groundTy_ = ty;
    }

    /// Синхронизировать только кэш центра после полного снимка движка:
    /// ground уже восстановлен, пересобирать его нельзя.
    void syncCenter(const vec3 focus)
    {
        const TileIndex c = tileIndexAt(focus, cfg_);
        groundTx_ = c.tx;
        groundTy_ = c.ty;
    }

    /// Снести всё окно: обязательно вызвать до того, как мир очистят
    /// (`clearScene`) или уничтожат, — иначе двойное освобождение тел.
    void dispose()
    {
        dropGround();
    }

    /// Тело и его форма снимаются вместе: форма земли — самый крупный
    /// объект заезда (сетка 193×193 плюс дерево Ньютона), и оставленная
    /// в мире она копилась бы до самого конца эволюции.
    private void dropGround()
    {
        if (ground_ !is null)
        {
            world_.destroyBody(ground_);
            ground_ = null;
        }
        if (groundShape_ !is null)
        {
            world_.destroyShape(groundShape_);
            groundShape_ = null;
        }
    }

    /// Сборка единого ground-тела окна из cached-сеток девяти тайлов: нижний
    /// левый тайл (tx0, ty0) даёт первые `cells` ячеек по каждой оси, остальные
    /// — следующие блоки по `cells` ячеек. Смежные тайлы на общей грани имеют
    /// одинаковые высоты (аналитический кэш), поэтому сшивка бесшовна и без
    /// пересчёта шума.
    private void rebuildGround(int cx, int cy)
    {
        dropGround();

        const int R = windowRadius_;
        const int tx0 = cx - R, ty0 = cy - R;
        const uint tilesPerSide = cast(uint)(2 * R + 1);
        const uint cells = cfg_.cells;
        const uint spanCells = tilesPerSide * cells;
        const uint grid = spanCells + 1;
        const size_t n = grid * grid;

        auto elev = New!(float[])(n);
        foreach (di; 0 .. tilesPerSide)
            foreach (dj; 0 .. tilesPerSide)
            {
                immutable tile = terrain_.tileData(tx0 + cast(int) di,
                    ty0 + cast(int) dj);
                foreach (f; 0 .. cells + 1)
                    foreach (r; 0 .. cells + 1)
                    {
                        const size_t gi = di * cells + f;
                        const size_t gj = dj * cells + r;
                        elev[gi * grid + gj] = tile.heights[f * (cells + 1) + r];
                    }
            }

        const float cell = cfg_.tileSize / cast(float) cells;
        const vec3 corner = shift_ + origin
            + frameForward * (cast(float) tx0 * cfg_.tileSize - gridHalfShift(cfg_))
            + frameRight * (cast(float) ty0 * cfg_.tileSize - gridHalfShift(cfg_));
        ground_ = world_.createHeightfieldGround(elev, grid, cell, corner);
        groundShape_ = ground_.shape;
        Delete(elev);
    }
}
