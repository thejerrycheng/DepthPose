using System.Runtime.InteropServices;
using UnityEngine;

public class MQXSkeleton : MonoBehaviour
{
    private const uint CommandSceneRootTransform = 0x00000004U;
    private const int MatrixFloatCount = 16;
    private const int FloatSizeBytes = 4;
    private const int MatrixPayloadBytes = MatrixFloatCount * FloatSizeBytes;

    [Header("Scene Root Transform")]
    [SerializeField]
    public Transform sceneRootTransform;
    [SerializeField]
    public MujocoStaticSceneLoader mujocoStaticSceneLoader;
    [SerializeField]
    public string sceneRootObjectName = "MujocoStaticScene";
    [SerializeField]
    public bool streamSceneRootTransform = false;
    [SerializeField]
    public float streamIntervalSeconds = 0.1f;
    [SerializeField]
    public bool logStreamDebug = false;

    private bool waitingForResult;
    private float nextStreamTime;

    // Start is called before the first frame update
    void Start()
    {
        ResolveSceneRootTransform();
    }

    // Update is called once per frame
    void Update()
    {
        if (waitingForResult)
        {
            uint result;
            if (!ML2NativePlugin.PullResult(out result))
            {
                return;
            }

            ML2NativePlugin.AcknowledgeResult(result); // result == ~0U means client disconnected
            waitingForResult = false;
            if (logStreamDebug)
            {
                Debug.Log("Scene root transform stream result: " + result);
            }
        }

        if (!streamSceneRootTransform || Time.time < nextStreamTime)
        {
            return;
        }

        nextStreamTime = Time.time + Mathf.Max(0.01f, streamIntervalSeconds);
        PushSceneRootTransform();
    }

    void PushSceneRootTransform()
    {
        Transform root = ResolveSceneRootTransform();
        if (root == null)
        {
            if (logStreamDebug)
            {
                Debug.LogWarning("Cannot stream scene root transform because no scene root was found.");
            }
            return;
        }

        byte[] data = MatrixToRowMajorFloatBytes(root.localToWorldMatrix);
        GCHandle handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        try
        {
            ML2NativePlugin.PushMessage(
                CommandSceneRootTransform,
                (uint)data.Length,
                handle.AddrOfPinnedObject()
            );
            waitingForResult = true;
        }
        finally
        {
            handle.Free();
        }
    }

    Transform ResolveSceneRootTransform()
    {
        if (sceneRootTransform != null)
        {
            return sceneRootTransform;
        }

        if (mujocoStaticSceneLoader == null)
        {
            mujocoStaticSceneLoader = FindObjectOfType<MujocoStaticSceneLoader>();
        }

        if (mujocoStaticSceneLoader != null && mujocoStaticSceneLoader.sceneRoot != null)
        {
            sceneRootTransform = mujocoStaticSceneLoader.sceneRoot;
            return sceneRootTransform;
        }

        if (!string.IsNullOrWhiteSpace(sceneRootObjectName))
        {
            GameObject sceneRootObject = GameObject.Find(sceneRootObjectName);
            if (sceneRootObject != null)
            {
                sceneRootTransform = sceneRootObject.transform;
            }
        }

        return sceneRootTransform;
    }

    static byte[] MatrixToRowMajorFloatBytes(Matrix4x4 matrix)
    {
        float[] values =
        {
            matrix.m00, matrix.m01, matrix.m02, matrix.m03,
            matrix.m10, matrix.m11, matrix.m12, matrix.m13,
            matrix.m20, matrix.m21, matrix.m22, matrix.m23,
            matrix.m30, matrix.m31, matrix.m32, matrix.m33,
        };

        byte[] payload = new byte[MatrixPayloadBytes];
        System.Buffer.BlockCopy(values, 0, payload, 0, MatrixPayloadBytes);
        return payload;
    }
}
