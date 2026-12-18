import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: root

    signal addPhotos

    implicitHeight: 56
    color: Theme.bg1

    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 1
        color: Theme.rule
    }

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: Theme.pad
        anchors.rightMargin: Theme.pad
        spacing: 12

        // The app icon, decoded from assets/app_icon.ico at startup (images.rs).
        Image {
            Layout.preferredWidth: 30
            Layout.preferredHeight: 30
            source: "image://fcs/app/icon"
            fillMode: Image.PreserveAspectFit
            smooth: true
            mipmap: true
            Accessible.ignored: true
        }

        Text {
            // The wordmark, as fcs-gui and the website set it: "Crop" in the accent.
            text: "Face<font color=\"%1\">Crop</font> Studio".arg(Theme.accent)
            textFormat: Text.StyledText
            Accessible.name: "Face Crop Studio"
            color: Theme.ink
            font.pixelSize: Theme.title
            font.weight: Font.DemiBold
        }

        // Only the macOS build is still a preview: no one has checked it on a real Mac yet.
        Rectangle {
            visible: Qt.platform.os === "osx"
            implicitWidth: previewLabel.implicitWidth + 14
            implicitHeight: 20
            radius: 10
            color: Theme.surface2

            Text {
                id: previewLabel
                anchors.centerIn: parent
                text: qsTr("macOS preview")
                color: Theme.ink3
                font.pixelSize: Theme.caption
            }
        }

        Item { Layout.fillWidth: true }

        StatusPill {}

        AppButton {
            iconPath: Icons.camera
            text: Studio.cameraOpen ? qsTr("Close camera") : qsTr("Camera")
            onClicked: Studio.cameraOpen ? Studio.closeCamera() : Studio.openCamera(0)
        }

        AppButton {
            variant: "primary"
            iconPath: Icons.plus
            text: qsTr("Add photos")
            onClicked: root.addPhotos()
        }

        IconButton {
            id: appMenuButton
            iconPath: Icons.more
            tip: qsTr("Settings and About")
            onClicked: appMenu.popup(appMenuButton, appMenuButton.width - appMenu.width, appMenuButton.height + 6)
        }
    }

    AppMenu {
        id: appMenu
        Action {
            text: qsTr("Restore default settings…")
            onTriggered: restoreDialog.open()
        }
        MenuSeparator {
            contentItem: Rectangle { implicitHeight: 1; color: Theme.rule }
        }
        Action {
            text: qsTr("About Face Crop Studio")
            onTriggered: aboutDialog.open()
        }
    }

    ChoiceDialog {
        id: restoreDialog
        title: qsTr("Restore default settings?")
        message: qsTr("Every setting goes back to how Face Crop Studio ships: size, framing, shape, enhancements, output and backend. Your photos stay; if the backend or confidence floor changes, their faces are found again and hand edits are lost.")
        choices: [
            { value: "restore", label: qsTr("Restore defaults"), variant: "primary" },
            { value: "cancel", label: qsTr("Cancel"), variant: "ghost" }
        ]
        onChosen: value => { if (value === "restore") Studio.restoreDefaults() }
    }

    ChoiceDialog {
        id: aboutDialog
        title: qsTr("Face Crop Studio %1").arg(Studio.version)
        topPadding: 30
        footerColor: Theme.bg1

        // Centred, as an About box is: icon, wordmark and version first, the small print last.
        contentItem: Column {
            width: aboutDialog.availableWidth
            spacing: 4

            Image {
                anchors.horizontalCenter: parent.horizontalCenter
                width: 88
                height: 88
                source: "image://fcs/app/icon"
                fillMode: Image.PreserveAspectFit
                smooth: true
                mipmap: true
                Accessible.ignored: true
            }
            Item { width: 1; height: 10 }
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: "Face<font color=\"%1\">Crop</font> Studio".arg(Theme.accent)
                textFormat: Text.StyledText
                color: Theme.ink
                font.pixelSize: Theme.display
                font.weight: Font.DemiBold
                Accessible.role: Accessible.Heading
                Accessible.name: aboutDialog.title
            }
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: qsTr("Version %1").arg(Studio.version)
                color: Theme.ink2
                font.pixelSize: Theme.body
            }
            Item { width: 1; height: 14 }
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: qsTr("Face Crop Studio uses a neural network to detect faces and automatically crop portraits at scale. Detection runs on this computer; nothing is uploaded.")
                color: Theme.ink2
                font.pixelSize: Theme.body
                lineHeight: 1.3
                wrapMode: Text.Wrap
            }
            Item { width: 1; height: 10 }
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: (Qt.platform.os === "osx" ? qsTr("The macOS app is a preview: it has not been checked on a real Mac yet.") + "\n" : "")
                    + qsTr("Face Crop Studio uses Qt %1 under the GNU LGPL v3; the licence notices ship beside the program.").arg(Studio.qtVersion)
                color: Theme.ink3
                font.pixelSize: Theme.caption
                lineHeight: 1.3
                wrapMode: Text.Wrap
            }
        }
        choices: [
            { value: "close", label: qsTr("Close"), variant: "primary" },
            { value: "website", label: qsTr("facecropstudio.com"), variant: "ghost" }
        ]
        onChosen: value => { if (value === "website") Qt.openUrlExternally("https://facecropstudio.com/") }
    }
}
