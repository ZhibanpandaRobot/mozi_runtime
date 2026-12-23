# Flashing an Image on the Arduino Uno Q

[简体中文](../zh/首次使用.md)

## 1. System Requirements

- The flashing tool runs on Windows x64 and Linux AMD64.
- The system image uses Debian.
- Python 3.10 or later is required.
- Arduino App Lab 0.12.0 or later is required.

## 2. Before Flashing

1. Download the system image from [Baidu Netdisk](https://pan.baidu.com/s/1kNYAiASQt5DdEj3AHnVU-A?pwd=1234). The access code is `1234`.
2. Download the flashing tool from [Baidu Netdisk](https://pan.baidu.com/s/1wxxVtQIG_kKw9OAFnTfMFQ?pwd=8eze). The access code is `8eze`.
3. Download [Arduino App Lab](https://www.arduino.cc/en/software/#app-lab-section).
4. Have one Arduino Uno Q board ready.
5. Have one jumper cap or a ribbon cable with a 2.54 mm pitch ready.
6. Have one USB-C cable ready.
7. Install Python 3.10 or later.
8. Boot the Arduino Uno Q into EDL mode.

   With the Uno Q powered off, use a jumper cap to short the `GND` and `USB_BOOT` pins as shown below.

   ![Shorting the GND and USB_BOOT pins on the Uno Q](../media/mozi_ImageFlash_01.JPG)

   With the jumper in place, connect the Uno Q to the computer using the USB cable. The board will enter EDL mode.

## 3. Flashing the Image

### Windows

1. Open the flashing tool folder and double-click `Start ImageFlash` to launch the tool.
2. In the image path field, select the `.tar.zst` image file you downloaded.

   ![Selecting the system image file](../media/mozi_ImageFlash_02.JPG)

3. For the first flash, we recommend selecting **Erase User Data** (擦除用户数据).

   ![Selecting Erase User Data](../media/mozi_ImageFlash_03.JPG)

4. Once the tool detects the device, click **Start Flashing** (开始刷写) and confirm in the dialog. Wait about 10 minutes for flashing to finish.
5. When the tool reports that flashing is complete, power off the Uno Q and remove the jumper.

   ![The flashing tool showing that flashing is complete](../media/mozi_ImageFlash_04.JPG)

### Linux

1. Disconnect the Uno Q from USB and any external power supply. On the `JCTL` header, short the upper `GND` pin to the lower `USB_BOOT` pin in the rightmost column. Reconnect the board to the computer with a USB-C data cable.
2. Open a terminal in your desktop environment, change to the application directory, and run `python3 ./unoq_image_flash.py`.
3. Click **Browse…** (浏览…) and select the local `.tar.zst` image file from the folder where you saved it.
4. Choose whether to erase user data.
5. Verify that the tool has detected the board in EDL mode, then click **Start Flashing** (开始刷写) and confirm.
6. Wait about 10 minutes for flashing to finish.

## 4. First-Time Setup

1. Connect the Arduino Uno Q to the computer using a USB cable.
2. Install and open Arduino App Lab.
3. Wait for the Uno Q to power up and appear in Arduino App Lab. On the first connection, before Wi-Fi is set up, the board appears under **Available via USB**. Select it to connect. If you connect over Wi-Fi, Arduino App Lab prompts for the account password. The default mozi password is `12345678`.

   ![Connecting to the Uno Q in Arduino App Lab](../media/mozi_ImageFlash_05.JPG)

4. Once connected, click the Wi-Fi icon in the lower-right corner of Arduino App Lab to set up Wi-Fi. If Wi-Fi is still unconfigured, the **Network Connection** dialog opens. You can also select **Connect Wi-Fi** in that dialog to complete setup.

   ![Setting up Wi-Fi in Arduino App Lab](../media/mozi_ImageFlash_06.JPG)

5. Select **Apps** in the left sidebar to find the default mozi app. Open the three-dot menu in the upper-right corner of the app tile and verify that **Run at startup** is enabled. Then click the tile to open the app editor.

   ![Opening the mozi app and checking its startup setting](../media/mozi_ImageFlash_07.JPG)

6. Click **Run** in the upper-right corner of Arduino App Lab and wait for mozi to start. If **Run at startup** is enabled, mozi will start automatically the next time the board boots.

   ![Starting the mozi control program](../media/mozi_ImageFlash_08.JPG)

7. Make sure the device you are browsing from and mozi are on the same subnet. Click the Wi-Fi icon to see mozi's IP address.

   ![Finding mozi's IP address](../media/mozi_ImageFlash_09.JPG)

   In a browser on that network, enter `IP:1024`, replacing `IP` with mozi's IP address, to open the mozi control interface.

   ![The mozi control interface](../media/mozi_ImageFlash_10.JPG)

8. Assign servo IDs.

   1) In the mozi workbench, click **Centering and Zeroing** (中位与标零) to open the servo configuration panel.

      ![Opening the servo configuration panel](../media/mozi_ServoConfig_01.JPG)

   2) Click **Release Torque Now** (立即卸力) to disable torque on all servos, then click **Enter Calibration** (进入校准).

      ![Entering calibration mode](../media/mozi_ServoConfig_02.JPG)

   3) Every servo starts with ID `1`. To avoid ID conflicts, connect only one servo at a time. You can use any servo port on the bus, as shown below. Assign IDs to all servos before installing them on the robot.

      ![Servo bus port locations](../media/mozi_ServoConfig_03.JPG) | ![Connecting a servo to the bus](../media/mozi_ServoConfig_04.JPG)

   4) Click **Scan Bus** (扫描总线) and wait for the scan to finish. In the **Current Servo ID** (舵机当前 ID) dropdown, select the servo whose ID you want to change. In the **Destination Joint** (改为关节) dropdown, select the corresponding joint. Click **Write ID** (写入 ID) and confirm. You can scan the bus again to verify the new ID.

      ![Assigning a servo ID](../media/mozi_ServoConfig_05.JPG)

   5) Repeat substeps 3 and 4 for each joint ID (`10`, `11`, `12`, `13`, `14`, `15`, `20`, `21`, `22`, `23`, `24`, `25`, `30`, `31`, `32`, `40`, `41`, `42`, and `50`) until every servo has its assigned ID.

9. Calibrate the servos.

   1) After installing the servos in their assigned joint positions, click **Centering and Zeroing** (中位与标零) in the mozi workbench to open the servo configuration panel.
   2) Click **Release Torque Now** (立即卸力) to disable torque on all servos. Click **Enter Calibration** (进入校准), then click **Scan Bus** (扫描总线) to find all servos.
   3) Use the views below to align the robot's joints in their neutral positions. If you do not have a calibration fixture, move each joint into its neutral position by hand.

      ![Front view of the neutral joint positions](../media/mozi_ServoCal_01.JPG) | ![Side view of the neutral joint positions](../media/mozi_ServoCal_02.JPG) | ![Neutral positions of the leg joints](../media/mozi_ServoCal_03.JPG)

   4) Once a joint is in its neutral position, click **Set Zero** (标零) for that joint as shown below. Repeat for each joint. Each servo will hold its neutral position after zeroing.

      ![Setting the servo zero position](../media/mozi_ServoCal_04.JPG)

10. Set the servo Kp and Kd values.

    1) After installing the servos in their assigned joint positions, click **Centering and Zeroing** (中位与标零) in the mozi workbench to open the servo configuration panel.

    2) Click **Release Torque Now** (立即卸力) to disable torque on all servos. Click **Enter Calibration** (进入校准), then click **Scan Bus** (扫描总线) to find all servos.

    3) Select each group in turn from the **Joint Group** (关节分组) dropdown. Set Kp and Kd in the order shown below. The recommended Kp values are `12` for leg joints and `8` for arm joints. Kd defaults to `0`.

       ![Setting servo Kp and Kd values](../media/mozi_ServoKpKdConfig.png)

If you are using the official mozi image and Arduino App Lab prompts you to update, you can skip the update.
