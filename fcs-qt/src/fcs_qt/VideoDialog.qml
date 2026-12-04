pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import QtQuick.Shapes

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
        // More videos queued behind the one on screen: keep its preview and trim.
        if (visible && videos > count && first === name) {
            count = videos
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
            TapHandler {
                enabled: root.hasTimeline
                onTapped: root.togglePlayback()
            }
            Text {
                anchors.centerIn: parent
                visible: root.picture === ""
                text: root.busy ? qsTr("Loading video…") : qsTr("Preview unavailable")
                color: Theme.ink2
                font.pixelSize: Theme.body
            }
        }
        ColumnLayout {
            id: timelineBox
            Layout.fillWidth: true
            spacing: 6

            RowLayout {
                Layout.fillWidth: true
                spacing: 8

                AbstractButton {
                    id: playButton
                    Layout.preferredWidth: 32
                    Layout.preferredHeight: 32
                    implicitWidth: 32
                    implicitHeight: 32
                    enabled: root.hasTimeline
                    hoverEnabled: true
                    focusPolicy: Qt.TabFocus
                    opacity: enabled ? 1 : 0.4
                    Accessible.role: Accessible.Button
                    Accessible.name: root.playing ? qsTr("Pause") : qsTr("Play")
                    ToolTip.visible: hovered
                    ToolTip.delay: 400
                    ToolTip.text: root.playing ? qsTr("Pause") : qsTr("Play")
                    onClicked: root.togglePlayback()

                    background: Rectangle {
                        radius: width / 2
                        color: playButton.down ? Theme.rule
                             : playButton.hovered ? Theme.rule : Theme.surface2
                        border.width: playButton.visualFocus ? 2 : 1
                        border.color: playButton.visualFocus ? Theme.focus
                                    : playButton.hovered ? Theme.rule2 : Theme.rule

                        Behavior on color { ColorAnimation { duration: Theme.fast } }
                    }

                    contentItem: Item {
                        Icon {
                            anchors.centerIn: parent
                            path: root.playing ? Icons.pause : Icons.play
                            filled: true
                            color: Theme.ink
                            size: 16
                        }
                    }
                }

                Text {
                    Layout.fillWidth: true
                    text: "<font color=\"%1\">%2</font> / %3"
                        .arg(Theme.ink)
                        .arg(root.clock(root.position))
                        .arg(root.clock(root.duration))
                    textFormat: Text.StyledText
                    Accessible.name: root.clock(root.position) + " / " + root.clock(root.duration)
                    color: Theme.ink3
                    font.pixelSize: Theme.caption
                    font.features: ({ "tnum": 1 })
                    elide: Text.ElideRight
                }
            }

            // Both tracks map [0..duration] onto [12 .. width - 12] so the playhead needle
            // and the inner edges of the [Start and End] brackets line up to the pixel.
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 1

                Slider {
                    id: scrubber
                    Layout.fillWidth: true
                    implicitHeight: 22
                    leftPadding: 4
                    rightPadding: 4
                    topPadding: 0
                    bottomPadding: 0
                    hoverEnabled: true
                    enabled: root.hasTimeline
                    opacity: enabled ? 1 : 0.4
                    to: root.duration
                    Accessible.name: qsTr("Playback position")
                    ToolTip.visible: (hovered || pressed) && root.hasTimeline
                    ToolTip.delay: 0
                    ToolTip.text: root.clock(value)
                    onMoved: root.scrub(value)
                    Keys.onSpacePressed: root.togglePlayback()

                    background: Item {
                        x: 12
                        y: 0
                        width: Math.max(0, scrubber.width - 24)
                        height: scrubber.height

                        Rectangle {
                            y: 11
                            width: parent.width
                            height: 6
                            radius: 3
                            color: Theme.surface2

                            Rectangle {
                                visible: root.hasTimeline && root.mode !== "current"
                                x: range.first.visualPosition * parent.width
                                width: Math.max(0, (range.second.visualPosition - range.first.visualPosition) * parent.width)
                                height: parent.height
                                radius: 3
                                color: Qt.alpha(Theme.accent, 0.28)
                            }
                            Rectangle {
                                width: scrubber.visualPosition * parent.width
                                height: parent.height
                                radius: 3
                                color: root.mode === "current" ? Theme.accent : Qt.alpha(Theme.ink, 0.45)
                            }
                        }
                    }

                    handle: Item {
                        x: scrubber.leftPadding + scrubber.visualPosition * (scrubber.availableWidth - width)
                        y: 0
                        width: 16
                        height: scrubber.height

                        Rectangle {
                            x: 6
                            y: 8
                            width: 4
                            height: 14
                            radius: 2
                            color: Qt.alpha(Theme.bg, 0.75)
                        }
                        Rectangle {
                            x: 7
                            y: 8
                            width: 2
                            height: 14
                            radius: 1
                            color: Theme.ink
                        }
                        Shape {
                            width: 16
                            height: 11
                            preferredRendererType: Shape.CurveRenderer
                            scale: scrubber.pressed ? 1.12 : scrubber.hovered ? 1.06 : 1
                            Behavior on scale { ScaleAnimator { duration: Theme.fast; easing.type: Easing.OutCubic } }

                            ShapePath {
                                strokeColor: scrubber.visualFocus ? Theme.focus
                                           : (scrubber.pressed || scrubber.hovered) ? Theme.accent : Theme.bg
                                strokeWidth: scrubber.visualFocus ? 1.8 : 1.3
                                fillColor: Theme.ink
                                joinStyle: ShapePath.RoundJoin
                                PathSvg { path: "M3 2.5A1.5 1.5 0 0 1 4.5 1h7A1.5 1.5 0 0 1 13 2.5v3.8L8 10.5L3 6.3z" }
                            }
                        }
                    }
                }

                Binding {
                    target: scrubber
                    property: "value"
                    value: root.position
                    when: !scrubber.pressed
                    restoreMode: Binding.RestoreNone
                }

                RangeSlider {
                    id: range
                    Layout.fillWidth: true
                    visible: root.mode !== "current" && (root.picture === "" || root.duration > 0)
                    enabled: root.hasTimeline
                    opacity: enabled ? 1 : 0.4
                    implicitHeight: 24
                    leftPadding: 2
                    rightPadding: 2
                    topPadding: 0
                    bottomPadding: 0
                    hoverEnabled: true
                    to: root.duration
                    Accessible.name: qsTr("Start and end of frame selection")
                    first.onMoved: root.scrub(first.value)
                    second.onMoved: root.scrub(second.value)

                    background: Item {
                        id: trimBg
                        x: 12
                        y: 0
                        width: Math.max(0, range.width - 24)
                        height: range.height

                        readonly property real selX: range.first.visualPosition * width
                        readonly property real selW: Math.max(0, (range.second.visualPosition - range.first.visualPosition) * width)

                        Rectangle {
                            y: 2
                            width: parent.width
                            height: 20
                            radius: 3
                            color: Theme.bg
                            border.width: 1
                            border.color: Theme.rule
                            clip: true

                            Repeater {
                                model: 21
                                delegate: Rectangle {
                                    required property int index
                                    readonly property bool major: index % 5 === 0
                                    x: (parent.width - 1) * index / 20
                                    anchors.bottom: parent.bottom
                                    anchors.bottomMargin: 1
                                    width: 1
                                    height: major ? 6 : 3
                                    color: Qt.alpha(Theme.rule2, major ? 0.42 : 0.24)
                                }
                            }
                        }

                        Item {
                            x: trimBg.selX
                            y: 1
                            width: trimBg.selW
                            height: 22

                            Rectangle {
                                anchors.fill: parent
                                anchors.topMargin: 2
                                anchors.bottomMargin: 2
                                color: Qt.alpha(Theme.accent, 0.2)
                            }
                            Rectangle {
                                anchors.top: parent.top
                                width: parent.width
                                height: 2
                                color: Theme.accent
                            }
                            Rectangle {
                                anchors.bottom: parent.bottom
                                width: parent.width
                                height: 2
                                color: Theme.accent
                            }
                            Text {
                                visible: parent.width >= 92
                                anchors.left: parent.left
                                anchors.leftMargin: 5
                                anchors.verticalCenter: parent.verticalCenter
                                text: qsTr("START")
                                color: Theme.peach
                                font.pixelSize: 10
                                font.weight: Font.Bold
                                font.letterSpacing: 0.4
                                Accessible.ignored: true
                            }
                            Text {
                                visible: parent.width >= 92
                                anchors.right: parent.right
                                anchors.rightMargin: 5
                                anchors.verticalCenter: parent.verticalCenter
                                text: qsTr("END")
                                color: Theme.peach
                                font.pixelSize: 10
                                font.weight: Font.Bold
                                font.letterSpacing: 0.4
                                Accessible.ignored: true
                            }
                        }

                        Text {
                            visible: trimBg.selW < 92 && trimBg.selX > 48
                            x: trimBg.selX - width - 13
                            anchors.verticalCenter: parent.verticalCenter
                            text: qsTr("START")
                            color: Theme.peach
                            font.pixelSize: 10
                            font.weight: Font.Bold
                            font.letterSpacing: 0.4
                            Accessible.ignored: true
                        }
                        Text {
                            visible: trimBg.selW < 92 && (trimBg.width - trimBg.selX - trimBg.selW) > 40
                            x: trimBg.selX + trimBg.selW + 13
                            anchors.verticalCenter: parent.verticalCenter
                            text: qsTr("END")
                            color: Theme.peach
                            font.pixelSize: 10
                            font.weight: Font.Bold
                            font.letterSpacing: 0.4
                            Accessible.ignored: true
                        }

                        Rectangle {
                            x: scrubber.visualPosition * parent.width - 1
                            y: 1
                            width: 2
                            height: 22
                            radius: 1
                            color: Qt.alpha(Theme.ink, 0.78)
                        }
                    }

                    first.handle: Item {
                        id: firstHandle
                        x: range.leftPadding + range.first.visualPosition * (range.availableWidth - width)
                        y: 1
                        width: 20
                        height: 22
                        ToolTip.visible: range.first.hovered || range.first.pressed
                        ToolTip.delay: 0
                        ToolTip.text: qsTr("Start %1").arg(root.clock(range.first.value))

                        Rectangle {
                            x: 0
                            width: 10
                            height: 22
                            topLeftRadius: 4
                            bottomLeftRadius: 4
                            topRightRadius: 0
                            bottomRightRadius: 0
                            color: range.first.pressed ? Theme.accentDown
                                 : range.first.hovered ? Theme.accentHover : Theme.accent
                            border.width: firstHandle.activeFocus ? 2 : 0
                            border.color: Theme.focus

                            Shape {
                                anchors.fill: parent
                                preferredRendererType: Shape.CurveRenderer
                                ShapePath {
                                    strokeColor: Theme.textOnAccent
                                    strokeWidth: 1.8
                                    fillColor: "transparent"
                                    capStyle: ShapePath.RoundCap
                                    joinStyle: ShapePath.RoundJoin
                                    PathSvg { path: "M3.5 7.5L6.8 11l-3.3 3.5" }
                                }
                            }
                        }
                    }

                    second.handle: Item {
                        id: secondHandle
                        x: range.leftPadding + range.second.visualPosition * (range.availableWidth - width)
                        y: 1
                        width: 20
                        height: 22
                        ToolTip.visible: range.second.hovered || range.second.pressed
                        ToolTip.delay: 0
                        ToolTip.text: qsTr("End %1").arg(root.clock(range.second.value))

                        Rectangle {
                            x: 10
                            width: 10
                            height: 22
                            topLeftRadius: 0
                            bottomLeftRadius: 0
                            topRightRadius: 4
                            bottomRightRadius: 4
                            color: range.second.pressed ? Theme.accentDown
                                 : range.second.hovered ? Theme.accentHover : Theme.accent
                            border.width: secondHandle.activeFocus ? 2 : 0
                            border.color: Theme.focus

                            Shape {
                                anchors.fill: parent
                                preferredRendererType: Shape.CurveRenderer
                                ShapePath {
                                    strokeColor: Theme.textOnAccent
                                    strokeWidth: 1.8
                                    fillColor: "transparent"
                                    capStyle: ShapePath.RoundCap
                                    joinStyle: ShapePath.RoundJoin
                                    PathSvg { path: "M6.5 7.5L3.2 11l3.3 3.5" }
                                }
                            }
                        }
                    }
                }
            }

            GridLayout {
                id: trimButtons
                Layout.fillWidth: true
                visible: root.mode !== "current" && (root.picture === "" || root.duration > 0)
                columns: width < startButton.implicitWidth + endButton.implicitWidth + 12 ? 1 : 3
                rowSpacing: 4
                columnSpacing: 8

                AppButton {
                    id: startButton
                    Layout.fillWidth: trimButtons.columns === 1
                    implicitHeight: 30
                    leftPadding: 10
                    rightPadding: 10
                    variant: "secondary"
                    iconPath: Icons.trimStart
                    font.pixelSize: Theme.caption
                    font.features: ({ "tnum": 1 })
                    text: qsTr("Start %1").arg(root.clock(range.first.value))
                    Accessible.name: qsTr("Set start to the previewed frame")
                    ToolTip.visible: hovered
                    ToolTip.delay: 400
                    ToolTip.text: qsTr("Set start to the previewed frame")
                    enabled: !root.busy && root.frameTime >= 0 && root.frameTime <= range.second.value
                    onClicked: range.first.value = root.frameTime
                }

                Item {
                    visible: trimButtons.columns === 3
                    Layout.fillWidth: true
                }

                AppButton {
                    id: endButton
                    Layout.fillWidth: trimButtons.columns === 1
                    implicitHeight: 30
                    leftPadding: 10
                    rightPadding: 10
                    variant: "secondary"
                    iconPath: Icons.trimEnd
                    font.pixelSize: Theme.caption
                    font.features: ({ "tnum": 1 })
                    text: qsTr("End %1").arg(root.clock(range.second.value))
                    Accessible.name: qsTr("Set end to the previewed frame")
                    ToolTip.visible: hovered
                    ToolTip.delay: 400
                    ToolTip.text: qsTr("Set end to the previewed frame")
                    enabled: !root.busy && root.frameTime >= range.first.value
                    onClicked: range.second.value = root.frameTime
                }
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
