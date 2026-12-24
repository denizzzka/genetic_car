module viewer.help;

import dagon;
import dagon.graphics.material : Transparent;
import dagon.graphics.shapes : ShapeQuad;
import dagon.render.hud : HUDShader;
import dagon.ui.textline : TextLine;
import dlib.image.color : Color4f;
import dlib.math.vector : Vector3f;

/// Подсказка с клавишами в углу окна; H показывает и скрывает её.
class HelpOverlay
{
    private enum string[] lines = [
        "Клавиши:",
        "  H  показать/скрыть подсказку",
        "  G  пуск/стоп отбора",
        "  V  живой заезд поколения",
        "  N  следующая машина",
        "  F  ускорение 1/2/4/8x",
        "  K  сохранить багги",
        "  L  загрузить багги",
        "  Shift+K/L сцена в файл/из файла",
        "  O  сохранить поколение",
        "  Shift+O загрузить поколение",
        "  D  скелет вместо кабины",
        "  R  сброс в 0-е поколение",
        "  мышь: ЛКМ поворот, ПКМ сдвиг, Ctrl+ЛКМ зум",
    ];

    private Entity[] entities;

    this(Scene scene)
    {
        const float pr = scene.application.pixelRatio;
        const float lineStep = 16.0f;

        auto mat = scene.addMaterial();
        mat.useCulling = false;
        mat.depthWrite = false;
        mat.blendMode = Transparent;
        mat.shader = New!HUDShader(scene);
        mat.baseColorFactor = Color4f(0.0f, 0.0f, 0.0f, 0.65f);
        auto panel = scene.addEntityHUD();
        panel.drawable = New!ShapeQuad(scene);
        panel.material = mat;
        panel.position = Vector3f(8.0f * pr, 8.0f * pr, 0.0f);
        panel.scaling = Vector3f(496.0f * pr,
            (lines.length * cast(size_t)lineStep + 16) * pr, 1.0f);
        entities ~= panel;

        foreach (i, line; lines)
        {
            auto text = New!TextLine(scene.application.fontManager.sans, line, scene);
            text.color = Color4f(0.95f, 0.95f, 0.95f, 1.0f);
            auto label = scene.addEntityHUD();
            label.drawable = text;
            label.position = Vector3f(16.0f * pr, (16.0f + i * lineStep) * pr, 0.0f);
            label.scaling = Vector3f(pr, pr, 1.0f);
            entities ~= label;
        }
    }

    void toggle()
    {
        const bool show = !entities[0].visible;
        foreach (e; entities)
            e.visible = show;
    }
}
