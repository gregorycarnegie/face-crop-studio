import QtQuick
import QtQuick.Controls
import QtTest
import "helpers.js" as H

Item {
    width: 420
    height: 1600

    DevelopTab {
        id: tab
        anchors.fill: parent
    }

    TestCase {
        name: "Develop"
        when: windowShown

        function photo(extra) {
            return Object.assign({
                "available": true, "ready": true, "edited": false, "others": 0, "replaces": 0,
                "kelvin": 5200, "tint": 8,
                "params": {
                    "exposure": 0, "white_balance": "as_shot",
                    "tone": { "contrast": 0.25 },
                    "color": {},
                    "detail": { "capture": { "amount": 0 }, "luminance_noise": 0, "color_noise": 0 },
                    "optics": { "vignetting": false, "defringe": 0 }
                }
            }, extra || {})
        }
        function row(title) {
            return H.descendant(tab, i => i.title === title && typeof i.moved === "function")
        }
        function button(text) {
            return H.descendant(tab, i => i.text === text && typeof i.clicked === "function")
        }

        function init() {
            tab.visible = true
            Studio.current = 0
            Studio.develop = { "available": false }
            Studio.calls = []
        }

        function test_a_photo_is_opened_when_the_tab_shows_it() {
            tab.visible = false
            Studio.develop = photo({ "ready": false })
            compare(Studio.called("openDevelop").length, 0)
            tab.visible = true
            compare(Studio.called("openDevelop").length, 1)
            verify(!row("Exposure").enabled)
            Studio.current = 1
            compare(Studio.called("openDevelop").length, 2)
            Studio.develop = photo()
            compare(Studio.called("openDevelop").length, 2)
            verify(row("Exposure").enabled)
        }

        function test_other_photos_say_why_there_is_nothing_to_set() {
            verify(!row("Exposure").visible)
            verify(H.descendant(tab, i => i.visible && i.text === "Open a camera RAW photo to develop it."))
        }

        function test_a_slider_shows_its_setting_and_sends_only_that() {
            Studio.develop = photo()
            const contrast = row("Contrast")
            compare(contrast.value, 25)
            contrast.moved(40)
            compare(Studio.called("updateDevelop")[0].args[0], { "tone": { "contrast": 0.4 } })
            row("Tint").moved(-3)
            compare(Studio.called("updateDevelop")[1].args[0],
                    { "white_balance": { "temperature": { "kelvin": 5200, "tint": -3 } } })
        }

        function test_a_photo_with_unknown_light_has_no_temperature() {
            Studio.develop = photo({ "kelvin": null, "tint": null })
            verify(!row("Temperature").visible)
            verify(row("Exposure").visible)
        }

        function test_copying_asks_before_it_replaces_other_settings() {
            Studio.develop = photo({ "others": 3 })
            button("Copy to 3 other RAW photos").clicked()
            compare(Studio.called("copyDevelop").length, 1)

            Studio.develop = photo({ "others": 3, "replaces": 2 })
            button("Copy to 3 other RAW photos").clicked()
            compare(Studio.called("copyDevelop").length, 1)
            const overlay = tab.Overlay.overlay
            const answer = text => H.descendant(overlay, i => i.text === text && typeof i.clicked === "function")
            tryVerify(() => answer("Replace") !== null)
            answer("Cancel").clicked()
            compare(Studio.called("copyDevelop").length, 1)
            button("Copy to 3 other RAW photos").clicked()
            tryVerify(() => answer("Replace") !== null)
            answer("Replace").clicked()
            compare(Studio.called("copyDevelop").length, 2)
        }
    }
}
