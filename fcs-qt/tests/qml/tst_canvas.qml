import QtQuick
import QtTest
import fcs_qt

// The canvas asks for the part on screen in full detail only when its own copy is too small.
TestCase {
    id: test
    name: "Canvas"
    when: windowShown
    visible: true
    width: 900
    height: 700

    Component { id: canvas; CanvasView { width: 900; height: 700 } }

    function picture(width) {
        return `data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' width='${width}' height='4'/>`
    }

    function init() {
        Studio.calls = []
        Studio.zoomed = null
        Studio.imageUrl = picture(8)
        Studio.currentRow = { "name": "a.jpg", "status": "done" }
        Studio.current = 0
    }
    function cleanup() {
        Studio.imageUrl = ""
        Studio.zoomed = null
        Studio.currentRow = null
        Studio.current = -1
    }
    function shown(width, height) {
        Studio.imageWidth = width
        Studio.imageHeight = height
        return createTemporaryObject(canvas, test)
    }

    function test_zooming_in_asks_for_the_part_on_screen() {
        const view = shown(8000, 4000)
        wait(200)
        compare(Studio.called("zoomTo").length, 0, "the copy is enough when fitted")
        view.zoomBy(8)
        tryVerify(() => Studio.called("zoomTo").length === 1)
        const [x, y, w, h, side] = Studio.called("zoomTo")[0].args
        verify(w > 0 && w <= 0.13 && x > 0.4 && Math.abs(x + w / 2 - 0.5) < 0.01, `${x} ${w}`)
        verify(h > 0 && h <= 1 && Math.abs(y + h / 2 - 0.5) < 0.01, `${y} ${h}`)
        verify(side >= 500 * Screen.devicePixelRatio)
        // Back out: what is no longer needed is let go.
        Studio.zoomed = { "url": picture(7), "over": Studio.imageUrl, "x": x, "y": y, "w": w, "h": h }
        view.fit()
        tryVerify(() => Studio.called("zoomTo").length === 2)
        compare(Studio.called("zoomTo")[1].args[4], 0)
    }

    function test_a_photo_the_copy_holds_whole_is_never_asked_for() {
        const view = shown(1600, 1200)
        view.zoomBy(8)
        wait(200)
        compare(Studio.called("zoomTo").length, 0)
    }

    function test_the_sharp_part_lies_where_it_belongs_and_hides_over_a_new_copy() {
        const view = shown(8000, 4000)
        const sharp = findChild(view, "sharp")
        Studio.zoomed = { "url": picture(7), "over": Studio.imageUrl, "x": 0.25, "y": 0.5, "w": 0.5, "h": 0.25 }
        tryVerify(() => sharp.visible)
        fuzzyCompare(sharp.x, sharp.parent.width * 0.25, 0.01)
        fuzzyCompare(sharp.height, sharp.parent.height * 0.25, 0.01)
        Studio.imageUrl = picture(9)
        verify(!sharp.visible)
    }
}
