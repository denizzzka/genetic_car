module physics_world.gpubatch;

import core.sys.posix.dlfcn : dlopen, dlsym, dlclose, RTLD_NOW;
import std.string : toStringz;

extern(C) alias CreateFn = void* function(uint, float);
extern(C) alias ErrorFn = const(char)* function();
extern(C) alias StepFn = void function(void*, float, const(float)*, const(float)*, uint);
extern(C) alias ReadFn = void function(void*, float*, uint);
extern(C) alias SnapshotFn = void function(void*, uint);
extern(C) alias BodySnapshotFn = void function(void*, uint, uint);
extern(C) alias DestroyFn = void function(void*);

/**
 * Обёртка над C-слоем PhysX 5 GPU. Библиотека грузится динамически: без
 * собранного PhysX приложение продолжает работать на CPU-движках.
 */
struct GpuBatch
{
    private void* lib_;
    private void* batch_;
    private uint count_;

    CreateFn create;
    ErrorFn lastError;
    StepFn stepFn;
    ReadFn readFn;
    SnapshotFn snapshotFn;
    SnapshotFn restoreFn;
    BodySnapshotFn snapshotBodyFn;
    BodySnapshotFn restoreBodyFn;
    DestroyFn destroyFn;

    static bool available()
    {
        auto lib = dlopen("libphysx_shim.so".toStringz, RTLD_NOW);
        if (lib is null)
            return false;
        dlclose(lib);
        return true;
    }

    this(uint count, float spacing)
    {
        lib_ = dlopen("libphysx_shim.so".toStringz, RTLD_NOW);
        if (lib_ is null)
            throw new Exception("не найдена libphysx_shim.so");
        create = cast(CreateFn) sym("px_batch_create");
        lastError = cast(ErrorFn) sym("px_last_error");
        stepFn = cast(StepFn) sym("px_batch_step");
        readFn = cast(ReadFn) sym("px_batch_read");
        snapshotFn = cast(SnapshotFn) sym("px_batch_snapshot");
        restoreFn = cast(SnapshotFn) sym("px_batch_restore");
        snapshotBodyFn = cast(BodySnapshotFn) sym("px_batch_snapshot_body");
        restoreBodyFn = cast(BodySnapshotFn) sym("px_batch_restore_body");
        destroyFn = cast(DestroyFn) sym("px_batch_destroy");
        if (create is null || lastError is null || stepFn is null
            || readFn is null || snapshotFn is null || restoreFn is null
            || snapshotBodyFn is null || restoreBodyFn is null
            || destroyFn is null)
            throw new Exception("в libphysx_shim.so нет нужных символов");

        count_ = count;
        batch_ = create(count, spacing);
        if (batch_ is null)
            throw new Exception("PhysX GPU: " ~ errorText);
    }

    ~this()
    {
        if (batch_ !is null && destroyFn !is null)
            destroyFn(batch_);
        if (lib_ !is null)
            dlclose(lib_);
    }

    private void* sym(string name)
    {
        return dlsym(lib_, name.toStringz);
    }

    private string errorText() const
    {
        if (lastError is null)
            return "нет текста ошибки";
        const char* p = lastError();
        if (p is null)
            return "нет текста ошибки";
        import core.stdc.string : strlen;
        return cast(string) p[0 .. strlen(p)].idup;
    }

    uint count() const @property
    {
        return count_;
    }

    void step(float dt, const(float)[] forcesX, const(float)[] forcesZ)
    {
        assert(forcesX.length == count_ && forcesZ.length == count_);
        stepFn(batch_, dt, forcesX.ptr, forcesZ.ptr, count_);
    }

    void read(float[] positions)
    {
        assert(positions.length >= count_ * 3);
        readFn(batch_, positions.ptr, count_);
    }

    void snapshot(uint slot)
    {
        snapshotFn(batch_, slot);
    }

    void restore(uint slot)
    {
        restoreFn(batch_, slot);
    }

    void snapshotBody(uint slot, uint index)
    {
        snapshotBodyFn(batch_, slot, index);
    }

    void restoreBody(uint slot, uint index)
    {
        restoreBodyFn(batch_, slot, index);
    }
}
