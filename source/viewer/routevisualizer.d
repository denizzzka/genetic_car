module viewer.routevisualizer;

import std.math;
import std.algorithm : min, max;

import dlib.core.memory;
import dlib.math.vector;

import dagon;

import frame.frame : origin, frameForward = forward, frameUp = up;
import physics_world : dropHeight, TerrainSurface, BuggyPhysics, fixedRoute,
    Route, ensureRouteAhead, trimRouteBehind, routeWindowHalfLength,
    routeCorridorHalfWidth, retryMinProgress;
import viewer.scene : carToScenePos;

/// Подъём ленты над рельефом, м. dagon не даёт polygonOffset из сущности,
/// поэтому depth bias делается подъёмом вершин: лента не тонет в поверхности
/// и не мерцает на её склонах.
enum float routeLift = 0.03f;

/// Ёмкость меша ленты: пара вершин на точку и по два треугольника на сегмент.
/// Окно маршрута держится в `2·routeWindowHalfLength` плюс перелёт сегмента,
/// поэтому этой ёмкости хватает с запасом.
enum size_t routeMeshCap = 512;

/// Ёмкость ленты первого участка: 15 м при шаге 1 м плюс запас.
enum size_t startMeshCap = 32;

/**
 * Второй слой поверх поверхности: лента вдоль бесконечного маршрута.
 *
 * Вершины ленты лежат на высоте рельефа плюс `routeLift` и переводятся в
 * координаты сцены через `carToScenePos` — как тайлы рельефа, сущность
 * висит в корне сцены. Меш один и переиспользуется: при сдвиге скользящего
 * окна маршрута вершины переписываются на месте, без New!/Delete в кадре.
 */
final class RouteVisualizer
{
    private Scene scene_;
    private TerrainSurface terrain_;
    private Material material_;
    private Mesh mesh_;
    private Entity entity_;

    /// Первые `retryMinProgress` метров окрашены иначе: на этом участке
    /// откаты запрещены, и его длину нужно видеть на глаз.
    private Material startMaterial_;
    private Mesh startMesh_;
    private Entity startEntity_;

    /// Скользящее окно маршрута вьюера: своё, независимое от фитнеса.
    private Route route_;

    this(Scene scene, TerrainSurface terrain)
    {
        scene_ = scene;
        terrain_ = terrain;

        mesh_ = makeMesh(routeMeshCap);
        startMesh_ = makeMesh(startMeshCap);

        material_ = scene.addMaterial();
        material_.baseColorFactor = Color4f(0.85f, 0.85f, 0.85f, 0.2f);
        material_.emissionFactor = Color4f(0.12f, 0.12f, 0.12f, 0.2f);
        material_.roughnessFactor = 0.6f;
        material_.metallicFactor = 0.0f;
        // Непрозрачный материал идёт в отложенный проход, где Geometry.frag
        // отсекает фрагменты по alphaTestThreshold (0.5), и alpha 0.3 стирает
        // ленту целиком. Transparent уводит её в forward-проход с блендингом.
        material_.blendMode = Transparent;

        startMaterial_ = scene.addMaterial();
        startMaterial_.baseColorFactor = Color4f(0.8f, 0.1f, 0.1f, 0.15f);
        startMaterial_.emissionFactor = Color4f(0.12f, 0.0f, 0.0f, 0.08f);
        startMaterial_.roughnessFactor = 0.6f;
        startMaterial_.metallicFactor = 0.0f;
        startMaterial_.blendMode = Transparent;

        entity_ = scene_.addEntity();
        entity_.drawable = mesh_;
        entity_.material = material_;

        startEntity_ = scene_.addEntity();
        startEntity_.drawable = startMesh_;
        startEntity_.material = startMaterial_;

        route_ = fixedRoute();
    }

    private Mesh makeMesh(size_t cap)
    {
        auto m = New!Mesh(scene_.assetManager);
        m.vertices = New!(Vector3f[])(cap);
        m.normals = New!(Vector3f[])(cap);
        m.texcoords = New!(Vector2f[])(cap);
        m.indices = New!(uint[3][])(cap);
        return m;
    }

    /// Передвинуть ленту за живой машиной.
    void update(BuggyPhysics live)
    {
        const vec3 focus = (live is null) ? origin : live.surfaceFocus;
        rebuild(focus);
    }

    /// Передвинуть ленту за точкой фокуса (виртуальная багги: без физики).
    void updateFocus(const vec3 focus)
    {
        rebuild(focus);
    }

    /// Вернуть окно к старту маршрута: живой заезд начинается с начала.
    void reset()
    {
        route_ = fixedRoute();
        rebuild(origin);
    }

    /// Откат: построить окно заново по месту снимка, не по старому курсору.
    void rewind(const vec3 focus)
    {
        route_ = fixedRoute();
        ensureRouteAhead(route_, max(0.0f, -focus.y) + routeWindowHalfLength);
        const proj = route_.project(focus, true);
        route_.cursor = proj.segment;
        ensureRouteAhead(route_, proj.s + routeWindowHalfLength);
        trimRouteBehind(route_, proj.s, routeWindowHalfLength);
        rebuild(route_);
    }

    /// Продвинуть окно маршрута к фокусу и переписать ленту по нему.
    private void rebuild(const vec3 focus)
    {
        const proj = route_.project(focus);
        route_.cursor = proj.segment;
        ensureRouteAhead(route_, proj.s + routeWindowHalfLength);
        trimRouteBehind(route_, proj.s, routeWindowHalfLength);
        rebuild(route_);
    }

    /// Перестроить ленту по текущему окну маршрута.
    private void rebuild(const Route route)
    {
        const auto pts = route.points;
        const auto arc = route.arc;
        const float baseS = route.arc[0];

        // Граница первого участка приходится на узел окна; если отрезок
        // пересекает её, строим обе ленты по общим точкам без разрыва.
        size_t split = 0;
        while (split < pts.length && arc[split] < retryMinProgress)
            ++split;
        if (split > 0 && split < pts.length)
            ++split;

        buildRibbon(mesh_, route, split, pts.length, baseS);
        buildRibbon(startMesh_, route, 0, split, baseS);
    }

    private void buildRibbon(Mesh mesh, const Route route,
        size_t from, size_t to, float baseS)
    {
        const auto pts = route.points;
        const size_t count = to > from ? to - from : 0;
        const size_t n = min(count, routeMeshCap / 2);
        if (n < 2)
        {
            // Ёмкость меша фиксирована: обнулять длину нельзя, иначе следующая
            // перестройка пишет в нулевой массив. Пустые треугольники не видны.
            foreach (ref tri; mesh.indices)
                tri = [0u, 0u, 0u];
            mesh.vertices[] = Vector3f(0.0f, 0.0f, 0.0f);
            mesh.normals[] = carToScenePos(frameUp);
            mesh.texcoords[] = Vector2f(0.0f, 0.0f);
            mesh.dataReady = true;
            mesh.calcBoundingBox();
            mesh.prepareVAO();
            return;
        }

        const size_t quads = n - 1;
        size_t vi;
        size_t ii;
        foreach (k; 0 .. n)
        {
            const size_t idx = from + k;
            const vec3 p = pts[idx];
            // Касательная по соседям: крайние точки берут одностороннюю.
            const vec3 a = pts[idx > 0 ? idx - 1 : 0];
            const vec3 b = pts[idx + 1 < pts.length ? idx + 1 : pts.length - 1];
            vec3 tan = b - a;
            tan.z = 0.0f;
            const float len = tan.length;
            const vec3 dir = (len > 1e-6f) ? tan / len : frameForward;
            const vec3 side = cross(vec3(0.0f, 0.0f, 1.0f), dir).normalized;

            const vec3 base = p
                + frameUp * (terrain_.heightAt(p) + dropHeight + routeLift);
            const vec3 l = base - side * routeCorridorHalfWidth;
            const vec3 r = base + side * routeCorridorHalfWidth;

            mesh.vertices[vi + 0] = carToScenePos(l);
            mesh.vertices[vi + 1] = carToScenePos(r);
            mesh.normals[vi + 0] = carToScenePos(frameUp);
            mesh.normals[vi + 1] = carToScenePos(frameUp);
            const float v = route.arc[idx] - baseS;
            mesh.texcoords[vi + 0] = Vector2f(0.0f, v);
            mesh.texcoords[vi + 1] = Vector2f(1.0f, v);

            vi += 2;
        }

        foreach (k; 0 .. quads)
        {
            const uint i0 = cast(uint)(k * 2);
            const uint i1 = i0 + 1;
            const uint i2 = i0 + 2;
            const uint i3 = i0 + 3;
            mesh.indices[ii++] = [i0, i2, i1];
            mesh.indices[ii++] = [i1, i2, i3];
        }
        // Хвост от предыдущего, более длинного окна - вырожденные треугольники.
        foreach (ref tri; mesh.indices[ii .. $])
            tri = [0u, 0u, 0u];

        mesh.dataReady = true;
        mesh.calcBoundingBox();
        mesh.prepareVAO();
    }
}
