//******************************************************************************
// This class demonstrates how to receive and process messages from a client.
// For a sample client implementation see client_ipc_umq.py in the viewer
// directory.
//******************************************************************************

using System.Text;
using UnityEngine;
using System;
using System.Collections.Generic;

public class IPCExtension : MonoBehaviour
{
    private const uint CommandPrintTransform = 0x00000000U;
    private const uint CommandUpdateMujocoScene = 0x00000001U;
    private const uint CommandUpdateHandKeypoints = 0x00000002U;
    private const uint CommandUpdatePseudoGripperTransforms = 0x00000003U;
    private static readonly string[] IgnoredMujocoBodyPoseNames = { "world" };
    private const int TransformFloatCount = 16;
    private const int FloatSizeBytes = 4;
    private const int TransformPayloadBytes = TransformFloatCount * FloatSizeBytes;

    // Start is called before the first frame update
    [SerializeField]
    public GameObject cube;
    [Header("Pseudo Gripper Tracking")]
    [SerializeField]
    public Transform gripperBaseTransform;
    [SerializeField]
    public Transform gripperFingerTransform;
    [SerializeField]
    public string gripperBaseObjectName = "Base";
    [SerializeField]
    public string gripperFingerObjectName = "Finger";
    [SerializeField]
    public MujocoStaticSceneLoader mujocoStaticSceneLoader;
    [SerializeField]
    public string[] ignoredMujocoBodyNames = { "cube_main" };
    [Header("Hand Keypoint Debug Rendering")]
    [SerializeField]
    public Transform handKeypointRoot;
    [SerializeField]
    public GameObject handKeypointPrefab;
    [SerializeField]
    public Material handKeypointMaterial;
    [SerializeField]
    public float handKeypointRadius = 0.015f;
    [SerializeField]
    public bool removeMissingHandKeypoints = true;
    [SerializeField]
    public bool logHandKeypointDebug = true;
    [SerializeField]
    public float handKeypointSummaryLogIntervalSeconds = 1.0f;

    private readonly Dictionary<string, GameObject> handKeypointObjects = new Dictionary<string, GameObject>();
    private float nextHandKeypointSummaryLogTime;
    private int handKeypointMessageCount;

    void Start()
    {

    }

    // Update is called once per frame
    void Update()
    {
        GetMessage(); // Process next message (if any)
    }

    // Get next message and process it
    bool GetMessage()
    {
        uint command;
        byte[] data;
        if (!ML2NativePlugin.PullMessage(out command, out data)) { return false; } // If there are no messages in the queue return false else get the next message
        ML2NativePlugin.PushResult(ProcessMessage(command, data)); // Process the message and send the result (uint) to the client
        ML2NativePlugin.AcknowledgeMessage(command); // Signal to the library that the message has been processed
        return true; // Done
    }

    // Process message
    uint ProcessMessage(uint command, byte[] data)
    {
        uint ret = 0;

        switch (command)
        {
        // Add your custom message calls here ---------------------------------
        case CommandPrintTransform: ret = MSG_PrintTransform(data); break;
        case CommandUpdateMujocoScene: ret = MSG_UpdateMujocoScene(data); break;
        case CommandUpdateHandKeypoints: ret = MSG_UpdateHandKeypoints(data); break;
        case CommandUpdatePseudoGripperTransforms: ret = MSG_UpdatePseudoGripperTransforms(data); break;
        case 0xFFFFFFFEU: ret = MSG_DebugMessage(data); break; // Sample message, feel free to remove it (and its method)
        case 0xFFFFFFFFU: ret = MSG_Disconnect(data); break; // Reserved, do not use 0xFFFFFFFF for your custom messages
        }

        return ret;
    }

    // Client disconnected
    uint MSG_Disconnect(byte[] data)
    {
        // Implement your OnClientDisconnected logic here
        return ~0U; // Return value does not matter since there is no client anymore
    }

    // Add your custom message methods here -----------------------------------
    // You can use the BitConverter class to unpack data (such as floats, ints) from the data byte array
    // See the RemoteUnityScene.cs script for more examples

    // Client sent a string for the debugger (Visual Studio)
    uint MSG_DebugMessage(byte[] data)
    {
        string str;
        try { str = Encoding.UTF8.GetString(data); } catch { return 0; } // Decode string and return 0 to the client if decode failed
        Debug.Log(str); // Send string to debugger
        return 1; // Return 1 to the client to indicate success
    }

    uint MSG_PrintTransform(byte[] data)
    {
        Matrix4x4 transformMatrix;
        if (!TryReadTransformMatrix(data, 0, out transformMatrix) || cube == null) { return 0; }

        ApplyTransformMatrix(cube.transform, transformMatrix);
        return 1;
    }

    uint MSG_UpdatePseudoGripperTransforms(byte[] data)
    {
        Matrix4x4 baseTransformMatrix;
        Matrix4x4 fingerTransformMatrix;
        if (!TryReadTransformMatrix(data, 0, out baseTransformMatrix) ||
            !TryReadTransformMatrix(data, TransformPayloadBytes, out fingerTransformMatrix))
        {
            return 0;
        }

        Transform baseTarget = ResolveGripperBaseTransform();
        Transform fingerTarget = ResolveGripperFingerTransform();
        if (baseTarget == null || fingerTarget == null)
        {
            Debug.LogWarning(
                "Received pseudo gripper transforms over IPC, but gripper base or finger target was not found.");
            return 0;
        }

        ApplyTransformMatrix(baseTarget, baseTransformMatrix);
        ApplyTransformMatrix(fingerTarget, fingerTransformMatrix);
        return 1;
    }

    static bool TryReadTransformMatrix(byte[] data, int byteOffset, out Matrix4x4 transformMatrix)
    {
        transformMatrix = Matrix4x4.identity;
        if (data == null || data.Length < byteOffset + TransformPayloadBytes)
        {
            return false;
        }

        float[] arrVertices = new float[TransformFloatCount];
        for (int i = 0; i < TransformFloatCount; ++i)
        {
            arrVertices[i] = BitConverter.ToSingle(data, byteOffset + (i * FloatSizeBytes));
        }

        transformMatrix = new Matrix4x4(
            new Vector4(arrVertices[0], arrVertices[4], arrVertices[8],  arrVertices[12]),
            new Vector4(arrVertices[1], arrVertices[5], arrVertices[9],  arrVertices[13]),
            new Vector4(arrVertices[2], arrVertices[6], arrVertices[10], arrVertices[14]),
            new Vector4(arrVertices[3], arrVertices[7], arrVertices[11], arrVertices[15])
        );
        return true;
    }

    static void ApplyTransformMatrix(Transform target, Matrix4x4 transformMatrix)
    {
        target.position = transformMatrix.GetColumn(3);
        target.rotation = transformMatrix.rotation;
    }

    uint MSG_UpdateHandKeypoints(byte[] data)
    {
        handKeypointMessageCount++;
        if (data == null || data.Length == 0)
        {
            LogHandKeypointWarning("Received empty hand keypoint payload.");
            return 0;
        }

        HandKeypointPayload payload;
        string keypointJson;
        try
        {
            keypointJson = Encoding.UTF8.GetString(data);
            payload = JsonUtility.FromJson<HandKeypointPayload>(keypointJson);
        }
        catch (Exception ex)
        {
            LogHandKeypointWarning("Failed to parse hand keypoint JSON: " + ex.Message + " Payload bytes: " + data.Length);
            return 0;
        }

        if (payload == null || payload.keypoints == null)
        {
            LogHandKeypointWarning("Parsed hand keypoint payload, but payload or keypoints was null. JSON preview: " + PreviewString(keypointJson, 240));
            return 0;
        }

        EnsureHandKeypointRoot();

        HashSet<string> activeNames = new HashSet<string>();
        int invalidKeypoints = 0;
        for (int i = 0; i < payload.keypoints.Length; i++)
        {
            HandKeypointEntry keypoint = payload.keypoints[i];
            Vector3 position;
            if (keypoint == null || string.IsNullOrWhiteSpace(keypoint.name) || !TryReadVector3(keypoint.position, out position))
            {
                invalidKeypoints++;
                if (logHandKeypointDebug)
                {
                    Debug.LogWarning("[HandKeypoints] Skipping invalid keypoint at index " + i + ": " + DescribeKeypoint(keypoint));
                }
                continue;
            }

            activeNames.Add(keypoint.name);
            UpdateHandKeypointObject(keypoint.name, position, false);
        }

        Vector3 centroid;
        if (TryReadVector3(payload.centroid, out centroid))
        {
            const string centroidName = "centroid";
            activeNames.Add(centroidName);
            UpdateHandKeypointObject(centroidName, centroid, true);
        }

        if (removeMissingHandKeypoints)
        {
            RemoveInactiveHandKeypoints(activeNames);
        }

        LogHandKeypointSummary(payload, data.Length, activeNames.Count, invalidKeypoints);
        return activeNames.Count > 0 ? 1U : 0U;
    }

    uint MSG_UpdateMujocoScene(byte[] data)
    {
        if (data == null || data.Length == 0) { return 0; }

        MujocoStaticSceneLoader loader = ResolveMujocoStaticSceneLoader();
        if (loader == null)
        {
            Debug.LogWarning("Received MuJoCo pose JSON over IPC, but no MujocoStaticSceneLoader was found.");
            return 0;
        }

        try
        {
            string poseJson = Encoding.UTF8.GetString(data);
            loader.UpdateSceneFromJson(poseJson, IgnoredMujocoBodyPoseNames);
        }
        catch (Exception ex)
        {
            Debug.LogWarning("Failed to update MuJoCo static scene from IPC pose JSON: " + ex.Message);
            return 0;
        }

        return 1;
    }

    void EnsureHandKeypointRoot()
    {
        if (handKeypointRoot != null)
        {
            return;
        }

        GameObject root = new GameObject("HandKeypointDebugMarkers");
        handKeypointRoot = root.transform;
        if (logHandKeypointDebug)
        {
            Debug.Log("[HandKeypoints] Created missing handKeypointRoot: " + root.name);
        }
    }

    void UpdateHandKeypointObject(string keypointName, Vector3 position, bool isCentroid)
    {
        GameObject keypointObject;
        if (!handKeypointObjects.TryGetValue(keypointName, out keypointObject) || keypointObject == null)
        {
            keypointObject = CreateHandKeypointObject(keypointName, isCentroid);
            handKeypointObjects[keypointName] = keypointObject;
            if (logHandKeypointDebug)
            {
                Debug.Log("[HandKeypoints] Created marker '" + keypointName + "' at " + FormatVector(position) + ". Active marker count: " + handKeypointObjects.Count);
            }
        }

        keypointObject.transform.position = position;
    }

    GameObject CreateHandKeypointObject(string keypointName, bool isCentroid)
    {
        GameObject keypointObject;
        if (handKeypointPrefab != null)
        {
            keypointObject = Instantiate(handKeypointPrefab);
            keypointObject.name = "hand_keypoint_" + keypointName;
            if (logHandKeypointDebug)
            {
                Debug.Log("[HandKeypoints] Instantiated prefab for '" + keypointName + "': " + handKeypointPrefab.name);
            }
        }
        else
        {
            keypointObject = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            keypointObject.name = "hand_keypoint_" + keypointName;
            Collider collider = keypointObject.GetComponent<Collider>();
            if (collider != null)
            {
                Destroy(collider);
            }
            if (logHandKeypointDebug)
            {
                Debug.Log("[HandKeypoints] Created primitive sphere for '" + keypointName + "'.");
            }
        }

        keypointObject.transform.SetParent(handKeypointRoot, true);
        keypointObject.transform.localScale = Vector3.one * handKeypointRadius * (isCentroid ? 3.0f : 2.0f);

        Renderer renderer = keypointObject.GetComponentInChildren<Renderer>();
        if (renderer != null)
        {
            if (handKeypointMaterial != null)
            {
                renderer.sharedMaterial = handKeypointMaterial;
            }
            else
            {
                renderer.material.color = isCentroid ? Color.yellow : Color.cyan;
            }
        }
        else
        {
            LogHandKeypointWarning("Marker '" + keypointName + "' has no Renderer in itself or children. It may exist but not be visible.");
        }

        return keypointObject;
    }

    void RemoveInactiveHandKeypoints(HashSet<string> activeNames)
    {
        List<string> namesToRemove = new List<string>();
        foreach (KeyValuePair<string, GameObject> pair in handKeypointObjects)
        {
            if (!activeNames.Contains(pair.Key))
            {
                namesToRemove.Add(pair.Key);
            }
        }

        for (int i = 0; i < namesToRemove.Count; i++)
        {
            string name = namesToRemove[i];
            GameObject keypointObject = handKeypointObjects[name];
            handKeypointObjects.Remove(name);
            if (keypointObject != null)
            {
                Destroy(keypointObject);
                if (logHandKeypointDebug)
                {
                    Debug.Log("[HandKeypoints] Removed inactive marker '" + name + "'.");
                }
            }
        }
    }

    void LogHandKeypointSummary(HandKeypointPayload payload, int byteCount, int activeCount, int invalidCount)
    {
        if (!logHandKeypointDebug || Time.time < nextHandKeypointSummaryLogTime)
        {
            return;
        }

        nextHandKeypointSummaryLogTime = Time.time + Mathf.Max(0.1f, handKeypointSummaryLogIntervalSeconds);
        string firstKeypoint = payload.keypoints.Length > 0 ? DescribeKeypoint(payload.keypoints[0]) : "none";
        string rootName = handKeypointRoot != null ? handKeypointRoot.name : "null";
        Debug.Log(
            "[HandKeypoints] messages=" + handKeypointMessageCount +
            ", payloadBytes=" + byteCount +
            ", payloadKeypoints=" + payload.keypoints.Length +
            ", activeMarkers=" + activeCount +
            ", cachedObjects=" + handKeypointObjects.Count +
            ", invalidSkipped=" + invalidCount +
            ", root=" + rootName +
            ", space=" + payload.space +
            ", units=" + payload.units +
            ", radius=" + handKeypointRadius +
            ", first=" + firstKeypoint);
    }

    void LogHandKeypointWarning(string message)
    {
        if (logHandKeypointDebug)
        {
            Debug.LogWarning("[HandKeypoints] " + message);
        }
    }

    static string DescribeKeypoint(HandKeypointEntry keypoint)
    {
        if (keypoint == null)
        {
            return "null";
        }

        return "name='" + keypoint.name + "', rawPosition=" + FormatFloatArray(keypoint.position);
    }

    static string FormatFloatArray(float[] values)
    {
        if (values == null)
        {
            return "null";
        }

        if (values.Length < 3)
        {
            return "length " + values.Length;
        }

        return "(" + values[0].ToString("F3") + ", " + values[1].ToString("F3") + ", " + values[2].ToString("F3") + ")";
    }

    static string FormatVector(Vector3 vector)
    {
        return "(" + vector.x.ToString("F4") + ", " + vector.y.ToString("F4") + ", " + vector.z.ToString("F4") + ")";
    }

    static string PreviewString(string value, int maxLength)
    {
        if (string.IsNullOrEmpty(value) || value.Length <= maxLength)
        {
            return value;
        }

        return value.Substring(0, maxLength) + "...";
    }

    static bool TryReadVector3(float[] values, out Vector3 vector)
    {
        vector = Vector3.zero;
        if (values == null || values.Length < 3)
        {
            return false;
        }

        vector = new Vector3(values[0], values[1], values[2]) / 1000.0f;
        return true;
    }

    MujocoStaticSceneLoader ResolveMujocoStaticSceneLoader()
    {
        if (mujocoStaticSceneLoader != null)
        {
            return mujocoStaticSceneLoader;
        }

        mujocoStaticSceneLoader = FindObjectOfType<MujocoStaticSceneLoader>();
        return mujocoStaticSceneLoader;
    }

    Transform ResolveGripperBaseTransform()
    {
        if (gripperBaseTransform != null)
        {
            return gripperBaseTransform;
        }

        gripperBaseTransform = FindTransformByName(gripperBaseObjectName);
        return gripperBaseTransform;
    }

    Transform ResolveGripperFingerTransform()
    {
        if (gripperFingerTransform != null)
        {
            return gripperFingerTransform;
        }

        gripperFingerTransform = FindTransformByName(gripperFingerObjectName);
        return gripperFingerTransform;
    }

    static Transform FindTransformByName(string objectName)
    {
        if (string.IsNullOrWhiteSpace(objectName))
        {
            return null;
        }

        GameObject target = GameObject.Find(objectName);
        return target != null ? target.transform : null;
    }

    [Serializable]
    public class HandKeypointPayload
    {
        public string space;
        public string units;
        public HandKeypointEntry[] keypoints;
        public float[] centroid;
    }

    [Serializable]
    public class HandKeypointEntry
    {
        public string name;
        public float[] position;
    }
}
