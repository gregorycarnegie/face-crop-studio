import QtQuick
import QtTest
import "helpers.js" as H

// A face shows the name that another program saved for it, and only its number without one.
Item {
    id: test
    width: 400
    height: 400

    Component {
        id: box
        FaceBox {
            property string name
            frameWidth: 400
            frameHeight: 400
            modelData: ({ index: 1, name: name, x: 0.2, y: 0.2, w: 0.3, h: 0.3, score: 0.9, quality: "High",
                          selected: true, manual: false, modified: false })
        }
    }

    TestCase {
        name: "FaceBox"
        when: windowShown

        function shown(name) {
            const face = createTemporaryObject(box, test, { name: name })
            return { face: face, label: H.descendant(face, i => i.visible && i.text === name) }
        }

        function test_a_named_face_shows_its_name() {
            const { face, label } = shown("Ann <b>Lee</b>")
            verify(label)
            compare(label.textFormat, Text.PlainText)
            compare(face.Accessible.name, "Face 2 · Ann <b>Lee</b>, High quality")
        }

        function test_a_long_name_is_cut_short() {
            const { label } = shown("A".repeat(200))
            compare(label.width, 140)
            verify(label.truncated)
        }

        function test_a_face_without_a_name_shows_its_number() {
            const { face, label } = shown("")
            verify(!label)
            compare(face.Accessible.name, "Face 2, High quality")
        }
    }
}
