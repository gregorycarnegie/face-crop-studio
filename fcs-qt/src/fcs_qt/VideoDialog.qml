pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

Dialog {
    id: root

    property int count
    property string name
    property string mode: "every"
    property string error
    property string picture
    property real duration: 0
    property real position: 0
    property real frameTime: 0
    property real requestedPosition: 0
    property real playOrigin: 0
    property bool busy: false
    property bool playing: false
    readonly property bool hasTimeline: duration > 0 && picture !== ""
    readonly property bool canTake: picture !== ""
        && (mode === "current" ? !busy && frameTime >= 0 : !hasTimeline || range.second.value > range.first.value)
        && (mode !== "every" || interval.acceptableInput)

    function show(videos, first) {
        if (videos === 0) {
            close()
            return
        }
        count = videos
        name = first
        error = ""
        playing = false
        picture = ""
        duration = 0
        position = 0
        frameTime = 0
        requestedPosition = 0
        busy = true
        open()
    }

    function requestPreview() {
        if (visible && !busy && hasTimeline) {
            requestedPosition = position
            busy = Studio.previewVideoAt(requestedPosition)
        }
    }

    function scrub(time) {
        playing = false
        position = time
        requestPreview()
    }

    function togglePlayback() {
        if (playing) {
            playing = false
            return
        }
        if (position >= duration)
            position = 0
        playOrigin = Date.now() - position * 1000
        playing = true
        requestPreview()
    }

    function take() {
        if (!canTake)
            return
        playing = false
        const single = mode === "current"
        const start = single ? frameTime : range.first.value
        const end = single ? frameTime : hasTimeline ? range.second.value : Infinity
        const step = mode === "every" ? Number.fromLocaleString(Qt.locale(), interval.text) : 0
        error = Studio.takeFrames(start, end, step)
    }

    function clock(seconds) {
        const ms = Math.round(Math.max(0, seconds) * 1000)
        const min = Math.floor(ms / 60000)
        const sec = String(Math.floor(ms / 1000) % 60).padStart(2, "0")
        const fraction = String(ms % 1000).padStart(3, "0")
        return min + ":" + sec + "." + fraction
    }

    anchors.centerIn: Overlay.overlay
    width: Math.min(640, (Overlay.overlay ? Overlay.overlay.width : 704) - 64)
    modal: true
    focus: true
    padding: 18
    closePolicy: Popup.CloseOnEscape
    title: qsTr("Choose video frames")
    onRejected: Studio.cancelVideos()
    onClosed: {
        playing = false
        picture = ""
    }

    Connections {
        target: Studio
        function onVideoPreview(time, duration, url, error) {
            if (!root.visible)
                return
            root.busy = false
            root.error = error
            if (url === "") {
                root.playing = false
                return
            }
            if (root.picture === "") {
                root.duration = duration
                range.setValues(0, duration)
            }
            root.picture = url
            root.frameTime = time
            if (root.position !== root.requestedPosition)
                Qt.callLater(root.requestPreview)
        }
    }

    Timer {
        interval: 50
        repeat: true
        running: root.visible && root.playing
        onTriggered: {
            root.position = Math.min(root.duration, Math.max(0, (Date.now() - root.playOrigin) / 1000))
            if (root.position >= root.duration)
                root.playing = false
            root.requestPreview()
        }
    }

    Overlay.modal: Rectangle { color: Qt.alpha(Theme.bg, 0.65) }

    background: Rectangle {
        radius: Theme.radius + 4
        color: Theme.surface
        border.width: 1
        border.color: Theme.rule
    }

    header: null

    contentItem: ColumnLayout {
        spacing: 8

        Text {
            Layout.fillWidth: true
            text: root.title
            color: Theme.ink
            font.pixelSize: Theme.title
            font.weight: Font.DemiBold
            Accessible.role: Accessible.Heading
        }
        Text {
            Layout.fillWidth: true
            text: root.count > 1 ? qsTr("%1 · %2 videos remaining").arg(root.name).arg(root.count) : root.name
            color: Theme.ink2
            font.pixelSize: Theme.body
            elide: Text.ElideMiddle
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(250, root.width * 0.5)
            radius: Theme.radiusSmall
            color: Theme.bg
            border.color: Theme.rule
            clip: true

            Image {
                anchors.fill: parent
                anchors.margins: 1
                source: root.picture
                fillMode: Image.PreserveAspectFit
                cache: false
            }
            Text {
                anchors.centerIn: parent
                visible: root.picture === ""
                text: root.busy ? qsTr("Loading video…") : qsTr("Preview unavailable")
                color: Theme.ink2
                font.pixelSize: Theme.body
            }
        }
        RowLayout {
            Layout.fillWidth: true
            AppButton {
                Layout.preferredWidth: 72
                variant: "ghost"
                text: root.playing ? qsTr("Pause") : qsTr("Play")
                enabled: root.hasTimeline
                onClicked: root.togglePlayback()
            }
            Slider {
                Layout.fillWidth: true
                enabled: root.hasTimeline
                to: root.duration
                value: root.position
                palette.highlight: Theme.accent
                Accessible.name: qsTr("Playback position")
                onMoved: root.scrub(value)
            }
            Text {
                text: root.clock(root.position) + " / " + root.clock(root.duration)
                color: Theme.ink2
                font.pixelSize: Theme.caption
                font.features: ({ "tnum": 1 })
            }
        }
        RowLayout {
            Layout.fillWidth: true
            visible: root.hasTimeline && root.mode !== "current"
            AppButton {
                variant: "ghost"
                text: qsTr("Start %1").arg(root.clock(range.first.value))
                Accessible.name: qsTr("Set start to the previewed frame")
                enabled: !root.busy && root.frameTime >= 0 && root.frameTime <= range.second.value
                onClicked: range.first.value = root.frameTime
            }
            RangeSlider {
                id: range
                Layout.fillWidth: true
                to: root.duration
                palette.highlight: Theme.accent
                Accessible.name: qsTr("Start and end of frame selection")
                first.onMoved: root.scrub(first.value)
                second.onMoved: root.scrub(second.value)
            }
            AppButton {
                variant: "ghost"
                text: qsTr("End %1").arg(root.clock(range.second.value))
                Accessible.name: qsTr("Set end to the previewed frame")
                enabled: !root.busy && root.frameTime >= range.first.value
                onClicked: range.second.value = root.frameTime
            }
        }
        Text {
            Layout.fillWidth: true
            visible: root.picture !== "" && root.duration === 0 && root.mode !== "current"
            text: qsTr("Duration unavailable. Frames will be taken from the whole video.")
            color: Theme.ink2
            font.pixelSize: Theme.caption
            wrapMode: Text.Wrap
        }
        RowLayout {
            Layout.fillWidth: true
            Segmented {
                Layout.fillWidth: true
                value: root.mode
                options: [
                    { value: "every", label: qsTr("Every…") },
                    { value: "all", label: qsTr("All frames") },
                    { value: "current", label: qsTr("Current frame") }
                ]
                onActivated: value => root.mode = value
            }
            TextField {
                id: interval
                Layout.preferredWidth: 70
                visible: root.mode === "every"
                text: "1"
                color: Theme.ink
                selectByMouse: true
                inputMethodHints: Qt.ImhFormattedNumbersOnly
                validator: DoubleValidator {
                    bottom: 0.001
                    top: 86400
                    decimals: 3
                    notation: DoubleValidator.StandardNotation
                }
                Accessible.name: qsTr("Seconds between frames")
                onAccepted: root.take()
                background: Rectangle {
                    radius: Theme.radiusSmall
                    color: Theme.surface
                    border.color: interval.activeFocus ? Theme.accent : Theme.rule
                }
            }
            Text {
                visible: root.mode === "every"
                text: qsTr("seconds")
                color: Theme.ink2
                font.pixelSize: Theme.caption
            }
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
        AppButton {
            Layout.leftMargin: root.padding
            Layout.bottomMargin: root.padding
            visible: root.count > 1
            variant: "ghost"
            text: qsTr("Skip video")
            onClicked: Studio.skipVideo()
        }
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
            text: root.mode === "current" ? qsTr("Take frame") : qsTr("Take frames")
            enabled: root.canTake
            onClicked: root.take()
        }
    }
}
