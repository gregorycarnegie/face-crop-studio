pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

// Which frames to take from videos just dropped or opened. Studio.takeFrames answers with why
// the value will not do, shown here, or empty once the videos are being read.
Dialog {
    id: root

    property int count
    property string name
    property string mode: "every"
    property string error

    function show(videos, first) {
        count = videos
        name = first
        error = ""
        open()
        field.forceActiveFocus()
    }

    function take() {
        error = Studio.takeFrames(mode, field.text)
        if (error === "")
            close()
    }

    anchors.centerIn: Overlay.overlay
    width: Math.min(480, (Overlay.overlay ? Overlay.overlay.width : 544) - 64)
    modal: true
    focus: true
    padding: 22
    topPadding: 20
    closePolicy: Popup.CloseOnEscape
    title: count === 1 ? qsTr("Take frames from %1").arg(name)
                       : qsTr("Take frames from %1 videos").arg(count)
    onRejected: Studio.cancelVideos()

    Overlay.modal: Rectangle { color: Qt.alpha(Theme.bg, 0.6) }

    background: Rectangle {
        radius: Theme.radius + 4
        color: Theme.surface
        border.width: 1
        border.color: Theme.rule
    }

    header: null

    contentItem: ColumnLayout {
        spacing: 12

        Text {
            Layout.fillWidth: true
            text: root.title
            color: Theme.ink
            font.pixelSize: Theme.title
            font.weight: Font.DemiBold
            wrapMode: Text.Wrap
            Accessible.role: Accessible.Heading
        }
        Text {
            Layout.fillWidth: true
            text: qsTr("Each frame joins the photos, named with its time and frame number, like clip_t00-01-23.500_f002505.")
            color: Theme.ink2
            font.pixelSize: Theme.body
            lineHeight: 1.3
            wrapMode: Text.Wrap
        }
        Segmented {
            Layout.fillWidth: true
            value: root.mode
            options: [
                { value: "every", label: qsTr("Every…") },
                { value: "at", label: qsTr("At times") },
                { value: "frames", label: qsTr("Frames") },
                { value: "all", label: qsTr("All frames") }
            ]
            onActivated: value => {
                root.mode = value
                root.error = ""
                field.text = { every: "1", at: "", frames: "", all: "" }[value]
            }
        }
        TextField {
            id: field

            Layout.fillWidth: true
            implicitHeight: 36
            leftPadding: 12
            visible: root.mode !== "all"
            text: "1"
            placeholderText: root.mode === "every" ? qsTr("Seconds, like 2.5")
                           : root.mode === "at" ? qsTr("Times, like 0:05, 1:23.5, 95")
                           : qsTr("Frame numbers, like 0, 120, 3600")
            placeholderTextColor: Theme.ink3
            selectByMouse: true
            color: Theme.ink
            selectionColor: Qt.alpha(Theme.accent, 0.4)
            selectedTextColor: Theme.ink
            font.pixelSize: Theme.body
            Accessible.name: placeholderText
            onAccepted: root.take()

            background: Rectangle {
                radius: Theme.radiusSmall
                color: Theme.surface
                border.width: field.activeFocus ? 2 : 1
                border.color: root.error !== "" ? Theme.red
                            : field.activeFocus ? Theme.accent : Theme.rule
            }

            // The unit, as NumberField shows "px": a bare "1" does not say it is seconds.
            Text {
                anchors.right: parent.right
                anchors.rightMargin: 12
                anchors.verticalCenter: parent.verticalCenter
                visible: root.mode === "every"
                text: qsTr("seconds")
                color: Theme.ink3
                font.pixelSize: Theme.body - 1
            }
        }
        Text {
            Layout.fillWidth: true
            visible: root.mode === "all"
            text: qsTr("Every frame of a long video is thousands of photos.")
            color: Theme.ink2
            font.pixelSize: Theme.body - 1
            wrapMode: Text.Wrap
        }
        Text {
            Layout.fillWidth: true
            visible: root.error !== ""
            text: root.error
            color: Theme.red
            font.pixelSize: Theme.body - 1
            wrapMode: Text.Wrap
            Accessible.role: Accessible.AlertMessage
        }
    }

    footer: RowLayout {
        spacing: 8

        Item { Layout.fillWidth: true }
        AppButton {
            Layout.bottomMargin: root.padding
            variant: "ghost"
            text: qsTr("Cancel")
            onClicked: root.reject()
        }
        AppButton {
            Layout.bottomMargin: root.padding
            Layout.rightMargin: root.padding
            variant: "primary"
            text: qsTr("Take frames")
            onClicked: root.take()
        }
    }
}
