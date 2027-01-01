import QtQuick
import QtQuick.Layouts

// Edits the current photo when it is a camera RAW file. Unlike the other tabs', these settings
// belong to the photo, and are saved beside it.
InspectorPage {
    id: root

    // See studio/develop.rs, publish_develop.
    readonly property var photo: Studio.develop
    readonly property var params: photo.params ?? null
    // The photo to get ready, by its place in the queue, or -1.
    readonly property int wanted: visible && photo.available && !photo.ready ? Studio.current : -1
    onWantedChanged: if (wanted >= 0) Studio.openDevelop()

    // A setting from -1 to 1, shown in hundredths.
    component Amount: SliderRow {
        required property string group
        required property string field

        Layout.fillWidth: true
        from: -100
        to: 100
        stepSize: 1
        value: Math.round((Studio.develop.params?.[group]?.[field] ?? 0) * 100)
        format: v => (v > 0 ? "+" : "") + Math.round(v)
        onMoved: v => Studio.updateDevelop({ [group]: { [field]: Math.round(v) / 100 } })
    }

    function setLight(kelvin, tint) {
        Studio.updateDevelop({ white_balance: { temperature: { kelvin: kelvin, tint: tint } } })
    }

    Text {
        Layout.fillWidth: true
        visible: !root.photo.available
        text: Studio.currentRow ? qsTr("Only camera RAW photos can be developed. Enhance adjusts the crops of any photo.")
                                : qsTr("Open a camera RAW photo to develop it.")
        wrapMode: Text.Wrap
        color: Theme.ink3
        font.pixelSize: Theme.body - 1
    }

    Section {
        Layout.fillWidth: true
        visible: root.photo.available
        enabled: root.photo.ready ?? false
        title: qsTr("Light")
        detail: enabled ? "" : qsTr("Opening…")

        SliderRow {
            Layout.fillWidth: true
            visible: (root.photo.kelvin ?? null) !== null
            title: qsTr("Temperature")
            from: Math.min(2000, root.photo.kelvin ?? 2000)
            to: Math.max(12000, root.photo.kelvin ?? 12000)
            stepSize: 50
            value: root.photo.kelvin ?? 5000
            format: v => qsTr("%1 K").arg(Math.round(v))
            onMoved: v => root.setLight(Math.round(v), root.photo.tint)
        }
        SliderRow {
            Layout.fillWidth: true
            visible: (root.photo.kelvin ?? null) !== null
            title: qsTr("Tint")
            from: -150
            to: 150
            stepSize: 1
            value: root.photo.tint ?? 0
            format: v => (v > 0 ? "+" : "") + Math.round(v)
            onMoved: v => root.setLight(root.photo.kelvin, Math.round(v))
        }
        AppButton {
            enabled: root.params !== null && root.params.white_balance !== "as_shot"
            variant: "ghost"
            text: qsTr("White balance as shot")
            onClicked: Studio.updateDevelop({ white_balance: "as_shot" })
        }
        SliderRow {
            Layout.fillWidth: true
            title: qsTr("Exposure")
            from: -5
            to: 5
            stepSize: 0.05
            value: root.params?.exposure ?? 0
            format: v => qsTr("%1 EV").arg((v > 0 ? "+" : "") + v.toFixed(2))
            onMoved: v => Studio.updateDevelop({ exposure: Math.round(v * 20) / 20 })
        }
        Amount { title: qsTr("Contrast"); group: "tone"; field: "contrast" }
        Amount { title: qsTr("Highlights"); group: "tone"; field: "highlights" }
        Amount { title: qsTr("Shadows"); group: "tone"; field: "shadows" }
        Amount { title: qsTr("Whites"); group: "tone"; field: "whites" }
        Amount { title: qsTr("Blacks"); group: "tone"; field: "blacks" }
    }

    Section {
        Layout.fillWidth: true
        visible: root.photo.available
        enabled: root.photo.ready ?? false
        title: qsTr("Presence")

        Amount { title: qsTr("Texture"); group: "tone"; field: "texture" }
        Amount { title: qsTr("Clarity"); group: "tone"; field: "clarity" }
        Amount { title: qsTr("Dehaze"); group: "tone"; field: "dehaze" }
        Amount { title: qsTr("Vibrance"); group: "color"; field: "vibrance" }
        Amount { title: qsTr("Saturation"); group: "color"; field: "saturation" }
    }

    Section {
        Layout.fillWidth: true
        visible: root.photo.available
        enabled: root.photo.ready ?? false
        title: qsTr("Detail and lens")

        SliderRow {
            Layout.fillWidth: true
            title: qsTr("Sharpening")
            to: 3
            stepSize: 0.05
            value: root.params?.detail.capture.amount ?? 0
            onMoved: v => Studio.updateDevelop({ detail: { capture: { amount: Math.round(v * 20) / 20 } } })
        }
        Amount { title: qsTr("Noise reduction"); group: "detail"; field: "luminance_noise"; from: 0 }
        Amount { title: qsTr("Colour noise reduction"); group: "detail"; field: "color_noise"; from: 0 }
        Amount { title: qsTr("Remove colour fringes"); group: "optics"; field: "defringe"; from: 0 }
        ToggleRow {
            Layout.fillWidth: true
            text: qsTr("Lighten dark corners")
            hint: qsTr("By the lens data in the photo, if it has any")
            on: root.params?.optics.vignetting ?? false
            onToggledTo: on => Studio.updateDevelop({ optics: { vignetting: on } })
        }
    }

    Section {
        Layout.fillWidth: true
        visible: root.photo.available
        title: qsTr("This photo")

        AppButton {
            enabled: root.photo.edited ?? false
            variant: "ghost"
            text: qsTr("Reset to original")
            onClicked: Studio.resetDevelop()
        }
        AppButton {
            readonly property int others: root.photo.others ?? 0
            visible: others > 0
            text: others === 1 ? qsTr("Copy to the other RAW photo") : qsTr("Copy to %1 other RAW photos").arg(others)
            onClicked: root.photo.replaces > 0 ? replaceDialog.open() : Studio.copyDevelop()
        }
        Text {
            Layout.fillWidth: true
            text: qsTr("Saved as you go, in an .xmp file beside the photo. The photo itself is never changed.")
            wrapMode: Text.Wrap
            color: Theme.ink3
            font.pixelSize: Theme.caption
        }
    }

    // Undo only covers the photo that is shown.
    ChoiceDialog {
        id: replaceDialog

        readonly property int count: root.photo.replaces ?? 0

        title: qsTr("Replace the other photos' settings?")
        message: count === 1 ? qsTr("1 photo was developed differently. Its settings will be lost.")
                             : qsTr("%1 photos were developed differently. Their settings will be lost.").arg(count)
        choices: [
            { value: "cancel", label: qsTr("Cancel"), variant: "primary" },
            { value: "replace", label: qsTr("Replace") }
        ]
        onChosen: value => {
            if (value === "replace")
                Studio.copyDevelop()
        }
    }
}
