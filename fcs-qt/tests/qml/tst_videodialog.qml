import QtQuick
import QtTest
import "helpers.js" as H

Item {
    width: 800
    height: 600

    VideoDialog {
        id: dialog
    }

    TestCase {
        name: "VideoDialog"
        when: windowShown

        function button(text) {
            return H.descendant(dialog.footer, i => i.text === text)
        }

        function init() {
            Studio.calls = []
            Studio.takeFramesError = ""
            dialog.mode = "every"
        }

        function cleanup() {
            dialog.close()
        }

        function test_take_sends_the_mode_and_value_and_closes() {
            dialog.show(1, "clip.mp4")
            tryVerify(() => dialog.opened)
            compare(dialog.title, "Take frames from clip.mp4")
            mouseClick(button("Take frames"))
            compare(Studio.called("takeFrames").length, 1)
            compare(Studio.called("takeFrames")[0].args, ["every", "1"])
            tryVerify(() => !dialog.visible)
        }

        function test_an_error_keeps_the_dialog_open_and_shows_why() {
            Studio.takeFramesError = "not a time: \"x\""
            dialog.show(2, "a.mp4")
            tryVerify(() => dialog.opened)
            compare(dialog.title, "Take frames from 2 videos")
            mouseClick(button("Take frames"))
            verify(dialog.visible)
            verify(H.descendant(dialog.contentItem, i => i.text === "not a time: \"x\"" && i.visible))
        }

        function test_cancel_forgets_the_videos() {
            dialog.show(1, "clip.mp4")
            tryVerify(() => dialog.opened)
            mouseClick(button("Cancel"))
            compare(Studio.called("cancelVideos").length, 1)
            compare(Studio.called("takeFrames").length, 0)
        }
    }
}
