import QtQuick
import QtTest
import "helpers.js" as H

Item {
    width: 800
    height: 680

    VideoDialog {
        id: dialog
    }

    Connections {
        target: Studio
        function onVideosWaiting(count, name) { dialog.show(count, name) }
    }

    TestCase {
        name: "VideoDialog"
        when: windowShown

        readonly property string preview: "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"

        function button(text) {
            return H.descendant(dialog.footer, i => i.text === text)
        }

        function control(text) {
            return H.descendant(dialog.contentItem, i => (i.text === text || i.Accessible.name === text) && i.visible)
        }

        function showClip(count, name) {
            Studio.videosWaiting(count, name)
            tryVerify(() => dialog.opened)
            verify(!button("Take frames").enabled)
            Studio.videoPreview(0, 6, preview, "")
            verify(button("Take frames").enabled)
        }

        function init() {
            Studio.calls = []
            Studio.takeFramesError = ""
            dialog.mode = "every"
        }

        function cleanup() {
            dialog.close()
        }

        function test_take_sends_the_marked_range_in_seconds() {
            showClip(1, "clip.mp4")
            verify(control("clip.mp4"))
            dialog.scrub(1.5)
            compare(Studio.called("previewVideoAt")[0].args, [1.5])
            Studio.videoPreview(1.5, 6, preview, "")
            mouseClick(control("Start 0:00.000"))
            dialog.scrub(4)
            Studio.videoPreview(4, 6, preview, "")
            mouseClick(control("End 0:06.000"))
            mouseClick(button("Take frames"))
            compare(Studio.called("takeFrames").length, 1)
            compare(Studio.called("takeFrames")[0].args, [1.5, 4, 1])
            Studio.videosWaiting(0, "")
            tryVerify(() => !dialog.visible)
        }

        function test_queuing_more_videos_keeps_the_current_preview_and_trim() {
            showClip(1, "clip.mp4")
            dialog.scrub(2)
            Studio.videoPreview(2, 6, preview, "")
            mouseClick(control("Start 0:00.000"))
            Studio.videosWaiting(3, "clip.mp4")
            verify(control("clip.mp4 · 3 videos remaining"))
            compare(dialog.picture, preview)
            compare(dialog.position, 2)
            verify(control("Start 0:02.000"))
        }

        function test_the_next_video_starts_with_its_own_range() {
            showClip(2, "a.mp4")
            verify(control("a.mp4 · 2 videos remaining"))
            dialog.scrub(3)
            Studio.videoPreview(3, 6, preview, "")
            mouseClick(control("Start 0:00.000"))
            Studio.videosWaiting(1, "b.mp4")
            Studio.videoPreview(0, 2, preview, "")
            verify(control("b.mp4"))
            verify(control("Start 0:00.000"))
            verify(control("End 0:02.000"))
            compare(dialog.position, 0)
        }

        function test_current_frame_uses_the_decoded_timestamp() {
            showClip(1, "clip.mp4")
            dialog.mode = "current"
            dialog.scrub(2)
            verify(!button("Take frame").enabled)
            Studio.videoPreview(2.031, 6, preview, "")
            mouseClick(button("Take frame"))
            compare(Studio.called("takeFrames")[0].args, [2.031, 2.031, 0])
        }

        function test_playback_requests_later_frames() {
            showClip(1, "clip.mp4")
            const play = control("Play")
            verify(play)
            verify(!play.text)
            verify(H.descendant(play, i => i.path === Icons.play && i.filled))
            mouseClick(play)
            verify(dialog.playing)
            Studio.videoPreview(0, 6, preview, "")
            tryVerify(() => Studio.called("previewVideoAt").some(call => call.args[0] > 0))
            const pause = control("Pause")
            verify(pause)
            verify(H.descendant(pause, i => i.path === Icons.pause && i.filled))
            mouseClick(pause)
            verify(!dialog.playing)
        }

        function test_timeline_playhead_and_trim_brackets_stay_aligned_and_distinct() {
            showClip(1, "clip.mp4")
            const scrubber = control("Playback position")
            const range = control("Start and end of frame selection")
            verify(scrubber)
            verify(range)
            compare(scrubber.width, range.width)

            // Dragging or scrubbing updates the playhead without breaking subsequent binding updates.
            dialog.scrub(3)
            Studio.videoPreview(3, 6, preview, "")
            compare(scrubber.value, 3)

            // Even when Start and End meet at the same timestamp, the left [ bracket stays left of
            // the right ] bracket so the two markers never overlap.
            range.setValues(3, 3)
            const startBracket = range.first.handle.children[0]
            const endBracket = range.second.handle.children[0]
            const startRight = range.first.handle.x + startBracket.x + startBracket.width
            const endLeft = range.second.handle.x + endBracket.x
            compare(startRight, endLeft)
        }

        function test_an_error_keeps_the_dialog_open_and_shows_why() {
            Studio.takeFramesError = "Choose a valid start and end on the timeline"
            showClip(2, "a.mp4")
            mouseClick(button("Take frames"))
            verify(dialog.visible)
            verify(control(Studio.takeFramesError))
        }

        function test_cancel_forgets_the_videos() {
            Studio.videosWaiting(1, "clip.mp4")
            tryVerify(() => dialog.opened)
            mouseClick(button("Cancel"))
            compare(Studio.called("cancelVideos").length, 1)
            compare(Studio.called("takeFrames").length, 0)
        }
    }
}
